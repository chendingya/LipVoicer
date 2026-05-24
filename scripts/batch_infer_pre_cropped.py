#!/usr/bin/env python3
"""
批量为“预裁剪嘴部视频”生成语音：
 - 遍历源根目录下所有 .mp4
 - 对每个视频调用 inference_pre_cropped.py，并把输出保存到目标根目录，保持与源根目录相同的子目录结构和文件名

用法示例：
  python scripts/batch_infer_pre_cropped.py \
      --src-root /4T/lipreading_dataset/lrs3_text_video/lrs3_video_seg24s/trainval \
      --dst-root /4T/lipreading_dataset/lrs3_text_video/lrs3_video_seg24s/generated_audio \
      --workers 1

说明：
 - workers>1 时会并行跑多个进程（占用显存增大，请酌情设置）。
 - 本脚本通过 Hydra 覆盖项传入 generate.video_path 和 generate.save_dir；其余配置沿用 configs/config.yaml。
 - 自 2025-10 起：仅保留 wav，不再保留/输出 mp4；支持通过 --skip-list 传入“已完成视频”清单（相对 src-root 的 mp4 路径），先剔除再分片，便于多机协同。
"""

import argparse
import os
import sys
import subprocess
import traceback
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from tqdm import tqdm


THIS_DIR = os.path.dirname(os.path.abspath(__file__))
LIPVOICER_DIR = os.path.dirname(THIS_DIR)
INFER_PATH = os.path.join(LIPVOICER_DIR, "inference_pre_cropped.py")


def find_mp4s(src_root: str):
    for root, _, files in os.walk(src_root):
        for fn in files:
            if fn.lower().endswith('.mp4'):
                yield os.path.join(root, fn)


def build_save_dir(dst_root: str, src_root: str, video_path: str) -> str:
    rel_dir = os.path.relpath(os.path.dirname(video_path), src_root)
    # 若视频就在根目录，rel_dir 可能为 "."，用空替代
    if rel_dir == ".":
        return dst_root
    return os.path.join(dst_root, rel_dir)


def _has_existing_audio(save_dir: str, video_path: str) -> bool:
    """检查目标目录下是否已存在与视频同名的最终音频文件（扁平化：save_dir/base.wav）。"""
    base = os.path.splitext(os.path.basename(video_path))[0]
    target_wav = os.path.join(save_dir, f"{base}.wav")
    return os.path.exists(target_wav)


def run_one(video_path: str, save_dir: str, staging_root: str, src_root: str, env: dict = None):
    """运行单个推理任务。
    返回 (status, info)；status in {"ok", "skip", "fail"}。
    - ok: 推理成功；info=None
    - skip: 已存在输出，跳过；info=原因
    - fail: 失败；info=错误/日志文本（截断到一定长度）
    """
    # 跳过已存在的输出（检查最终目标处是否已有音频）
    if _has_existing_audio(save_dir, video_path):
        return ("skip", "existing audio found")

    base = os.path.splitext(os.path.basename(video_path))[0]
    # 构建暂存目录（与源相同的相对结构），避免提前创建最终输出目录
    rel_dir = os.path.relpath(os.path.dirname(video_path), src_root)
    staging_save_dir = os.path.join(staging_root, rel_dir if rel_dir != "." else "")
    os.makedirs(staging_save_dir, exist_ok=True)
    # 日志写入暂存目录
    log_path = os.path.join(staging_save_dir, f"{base}_run.log")

    cmd = [
        sys.executable, INFER_PATH,
        f"generate.video_path={video_path}",
        f"generate.save_dir={staging_save_dir}",
    ]
    try:
        with open(log_path, 'w', buffering=1) as logf:
            proc = subprocess.run(
                cmd,
                cwd=LIPVOICER_DIR,
                env=env,
                stdout=logf,
                stderr=logf,
                text=True,
            )
        if proc.returncode == 0:
            # 子进程成功返回后，将暂存产物移动到最终目录
            stage_base_dir = os.path.join(staging_save_dir, base)
            if not os.path.isdir(stage_base_dir):
                # 未发现产物，视为失败
                try:
                    with open(log_path, 'r') as f:
                        content = f.read()
                except Exception:
                    content = "inference returned 0 but no outputs found"
                # 将失败日志迁移到 <seg24s>/<subset>_generate_log/<rel_dir>/<base>.log
                subset = os.path.basename(src_root)
                logs_root = os.path.join(os.path.dirname(src_root), f"{subset}_generate_log")
                rel_subdir = os.path.relpath(os.path.dirname(video_path), src_root)
                final_log_dir = os.path.join(logs_root, rel_subdir if rel_subdir != "." else "")
                os.makedirs(final_log_dir, exist_ok=True)
                try:
                    with open(os.path.join(final_log_dir, f"{base}.log"), 'w') as f:
                        f.write(content)
                except Exception:
                    pass
                # 清理本视频的 staging 残留
                try:
                    if os.path.isdir(stage_base_dir):
                        shutil.rmtree(stage_base_dir, ignore_errors=True)
                    if os.path.exists(log_path):
                        os.remove(log_path)
                    if os.path.isdir(staging_save_dir) and not os.listdir(staging_save_dir):
                        os.rmdir(staging_save_dir)
                except OSError:
                    pass
                return ("fail", content)

            dest_parent = save_dir  # 扁平化：最终产物直接放在父目录下（不创建 base/ 和 guidance 子目录）
            os.makedirs(dest_parent, exist_ok=True)

            # 在 staging 中递归查找以 base 命名的 wav（若未找到则视为失败）
            found_wav = None
            for root, _, files in os.walk(stage_base_dir):
                for fn in files:
                    lower = fn.lower()
                    if lower.endswith('_run.log') or lower == 'lipreading_prediction.txt' or lower.endswith('.wav.spec'):
                        continue
                    if lower == f"{base}.wav" and found_wav is None:
                        found_wav = os.path.join(root, fn)
            if found_wav is None:
                # 未找到严格同名的 wav，视为失败：记录日志并清理暂存目录
                try:
                    with open(log_path, 'r') as f:
                        content = f.read()
                except Exception:
                    content = "inference returned 0 but expected base.wav not found"

                subset = os.path.basename(src_root)
                logs_root = os.path.join(os.path.dirname(src_root), f"{subset}_generate_log")
                rel_subdir = os.path.relpath(os.path.dirname(video_path), src_root)
                final_log_dir = os.path.join(logs_root, rel_subdir if rel_subdir != "." else "")
                os.makedirs(final_log_dir, exist_ok=True)
                try:
                    with open(os.path.join(final_log_dir, f"{base}.log"), 'w') as f:
                        f.write(content)
                except Exception:
                    pass
                # 清理本视频的 staging 残留
                try:
                    if os.path.isdir(stage_base_dir):
                        shutil.rmtree(stage_base_dir, ignore_errors=True)
                    if os.path.exists(log_path):
                        os.remove(log_path)
                    if os.path.isdir(staging_save_dir) and not os.listdir(staging_save_dir):
                        os.rmdir(staging_save_dir)
                except OSError:
                    pass
                return ("fail", content)

            # 将找到的产物移动到最终目录，仅保留 wav（如存在则不覆盖）
            if found_wav:
                dst_wav = os.path.join(dest_parent, f"{base}.wav")
                if not os.path.exists(dst_wav):
                    shutil.move(found_wav, dst_wav)

            # 其他非必要文件全部删除
            for root, _, files in os.walk(stage_base_dir):
                for fn in files:
                    p = os.path.join(root, fn)
                    try:
                        if os.path.exists(p):
                            os.remove(p)
                    except OSError:
                        pass

            # 清理空的暂存目录
            try:
                if os.path.isdir(stage_base_dir) and not os.listdir(stage_base_dir):
                    os.rmdir(stage_base_dir)
                if os.path.isdir(staging_save_dir) and not os.listdir(staging_save_dir):
                    os.rmdir(staging_save_dir)
            except OSError:
                pass

            # 成功则删除临时日志，避免噪音
            try:
                os.remove(log_path)
            except OSError:
                pass
            return ("ok", None)
        else:
            # 失败则读取日志内容返回
            try:
                with open(log_path, 'r') as f:
                    content = f.read()
            except Exception:
                content = f"returncode={proc.returncode}; failed to read log file"
            # 截断日志避免过大
            max_len = 20000
            if len(content) > max_len:
                content = content[-max_len:]
            # 将失败日志迁移到 <seg24s>/<subset>_generate_log/<rel_dir>/<base>.log，并清理 staging
            subset = os.path.basename(src_root)
            logs_root = os.path.join(os.path.dirname(src_root), f"{subset}_generate_log")
            rel_subdir = os.path.relpath(os.path.dirname(video_path), src_root)
            final_log_dir = os.path.join(logs_root, rel_subdir if rel_subdir != "." else "")
            os.makedirs(final_log_dir, exist_ok=True)
            try:
                with open(os.path.join(final_log_dir, f"{base}.log"), 'w') as f:
                    f.write(content)
            except Exception:
                pass
            try:
                stage_base_dir = os.path.join(staging_save_dir, base)
                if os.path.isdir(stage_base_dir):
                    shutil.rmtree(stage_base_dir, ignore_errors=True)
                if os.path.exists(log_path):
                    os.remove(log_path)
                if os.path.isdir(staging_save_dir) and not os.listdir(staging_save_dir):
                    os.rmdir(staging_save_dir)
            except OSError:
                pass
            return ("fail", content)
    except Exception:
        tb = traceback.format_exc()
        # 将异常日志迁移到日志目录
        subset = os.path.basename(src_root)
        logs_root = os.path.join(os.path.dirname(src_root), f"{subset}_generate_log")
        rel_subdir = os.path.relpath(os.path.dirname(video_path), src_root)
        final_log_dir = os.path.join(logs_root, rel_subdir if rel_subdir != "." else "")
        os.makedirs(final_log_dir, exist_ok=True)
        try:
            with open(os.path.join(final_log_dir, f"{base}.log"), 'w') as f:
                f.write(tb)
        except Exception:
            pass
        # 清理 staging
        try:
            stage_base_dir = os.path.join(staging_save_dir, base)
            if os.path.isdir(stage_base_dir):
                shutil.rmtree(stage_base_dir, ignore_errors=True)
            if os.path.exists(log_path):
                os.remove(log_path)
            if os.path.isdir(staging_save_dir) and not os.listdir(staging_save_dir):
                os.rmdir(staging_save_dir)
        except OSError:
            pass
        return ("fail", tb)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src-root', required=True, help='源数据根目录（包含已裁剪的嘴部视频，递归查找 .mp4）')
    parser.add_argument('--dst-root', required=True, help='输出根目录（保持与源根目录一致的子目录结构）')
    parser.add_argument('--workers', type=int, default=1, help='并行进程数；>1 时占用显存更多')
    parser.add_argument('--num-shards', type=int, default=1, help='将数据等分为 num-shards 份，用于多进程/多机并行。')
    parser.add_argument('--shard-id', type=int, default=0, help='本进程负责的分片 ID，范围 [0, num-shards)。')
    parser.add_argument('--num-sub-shards', type=int, default=1, help='在大分片内部进一步细分的数量（用于多卡跑同一个大分片）。')
    parser.add_argument('--sub-shard-id', type=int, default=0, help='本进程负责的子分片 ID，范围 [0, num-sub-shards)。')
    parser.add_argument('--skip-list', type=str, default=None, help='已完成视频清单（文本文件），每行一个“相对 src-root 的 mp4 路径”或绝对路径；读取后将先剔除再分片。')
    args = parser.parse_args()

    src_root = os.path.abspath(args.src_root)
    dst_root = os.path.abspath(args.dst_root)
    os.makedirs(dst_root, exist_ok=True)
    # 加载跳过清单（支持相对/绝对路径；相对路径基于 src_root）
    skip_set = set()
    if args.skip_list:
        skip_path = os.path.abspath(args.skip_list)
        try:
            with open(skip_path, 'r') as f:
                for line in f:
                    s = line.strip()
                    if not s or s.startswith('#'):
                        continue
                    if os.path.isabs(s):
                        absp = os.path.abspath(s)
                    else:
                        absp = os.path.abspath(os.path.join(src_root, s))
                    skip_set.add(absp)
        except Exception as e:
            print(f"警告：读取 --skip-list 失败：{e}")
    if skip_set:
        print(f"加载跳过清单：{len(skip_set)} 条。将先剔除这些视频再进行分片与调度。")


    # 参数校验
    if args.num_shards < 1:
        print(f"num-shards 必须 >= 1，收到: {args.num_shards}")
        sys.exit(2)
    if not (0 <= args.shard_id < args.num_shards):
        print(f"shard-id 必须在 [0, {args.num_shards})，收到: {args.shard_id}")
        sys.exit(2)
    if args.num_sub_shards < 1:
        print(f"num-sub-shards 必须 >= 1，收到: {args.num_sub_shards}")
        sys.exit(2)
    if not (0 <= args.sub_shard_id < args.num_sub_shards):
        print(f"sub-shard-id 必须在 [0, {args.num_sub_shards})，收到: {args.sub_shard_id}")
        sys.exit(2)

    def _shard_info(path: str):
        # 使用相对路径的 MD5 哈希，实现稳定分片
        rel = os.path.relpath(path, src_root)
        h = hashlib.md5(rel.encode('utf-8')).hexdigest()
        val = int(h[:8], 16)
        main_shard = val % args.num_shards
        sub_shard = (val // args.num_shards) % args.num_sub_shards
        return main_shard, sub_shard

    jobs = []
    pre_skipped = []
    total_found = 0
    assigned = 0
    # 准备暂存根目录
    staging_root = os.path.join(dst_root, ".staging")
    os.makedirs(staging_root, exist_ok=True)
    for vp in find_mp4s(src_root):
        total_found += 1
        # 若在跳过清单中，直接跳过（先剔除再分片）
        if vp in skip_set:
            pre_skipped.append(vp)
            continue
        
        m_shard, s_shard = _shard_info(vp)
        if m_shard != args.shard_id:
            continue  # 不属于当前大分片
        if s_shard != args.sub_shard_id:
            continue  # 不属于当前子分片
            
        assigned += 1
        save_dir = build_save_dir(dst_root, src_root, vp)
        if _has_existing_audio(save_dir, vp):
            pre_skipped.append(vp)
        else:
            jobs.append((vp, save_dir))

    shard_desc = f"{args.shard_id}/{args.num_shards}"
    if args.num_sub_shards > 1:
        shard_desc += f" (sub {args.sub_shard_id}/{args.num_sub_shards})"

    print(
        f"总计发现 {total_found} 个视频；分片 {shard_desc} 分配到 {assigned} 个。其中已存在音频跳过 {len(pre_skipped)}，待处理 {len(jobs)}。\n输出根目录: {dst_root}"
    )

    # 继承当前环境，便于使用相同 conda 环境
    env = os.environ.copy()

    if args.workers <= 1:
        # 串行
        ok, failed = 0, 0
        failed_list = []
        if len(jobs) > 0:
            with tqdm(total=len(jobs), desc="Processing", unit="video") as pbar:
                for (vp, sd) in jobs:
                    status, info = run_one(vp, sd, staging_root, src_root, env)
                    if status == "ok":
                        ok += 1
                    elif status == "skip":
                        pre_skipped.append(vp)
                    else:
                        failed += 1
                        failed_list.append((vp, info))
                        # 仅失败时在控制台提示一行
                        pbar.write(f"[FAIL] {vp}")
                    pbar.update(1)
                    pbar.set_postfix(ok=ok, fail=failed, skip=len(pre_skipped))
        # 汇总
        total = ok + failed + len(pre_skipped)
        print("\n==== 批处理汇总（串行） ====")
        print(f"总数: {total} | 成功: {ok} | 失败: {failed} | 跳过: {len(pre_skipped)}")
        if failed_list:
            print("\n失败清单：")
            for idx, (vp, err) in enumerate(failed_list, 1):
                print(f"[{idx}] {vp}\n--- 错误日志（截断） ---\n{err}\n--------------------------\n")
        # 清理 .staging（尽量清空临时目录）
        try:
            if os.path.isdir(staging_root):
                shutil.rmtree(staging_root, ignore_errors=True)
        except Exception:
            pass
        # 将汇总写入目标根目录日志
        try:
            summary_path = os.path.join(dst_root, 'batch_summary.log')
            with open(summary_path, 'w') as f:
                f.write(f"总数: {total} | 成功: {ok} | 失败: {failed} | 跳过: {len(pre_skipped)}\n")
                if pre_skipped:
                    f.write("\n跳过（已存在音频）：\n")
                    for vp in pre_skipped:
                        f.write(vp + "\n")
                if failed_list:
                    f.write("\n失败清单：\n")
                    for vp, err in failed_list:
                        f.write(f"{vp}\n--- 错误日志（截断） ---\n{err}\n--------------------------\n\n")
        except Exception:
            pass
        sys.exit(1 if failed else 0)
    else:
        # 并行
        ok, failed = 0, 0
        failed_list = []
        if len(jobs) > 0:
            with ProcessPoolExecutor(max_workers=args.workers) as ex, \
                 tqdm(total=len(jobs), desc="Processing", unit="video") as pbar:
                fut2job = {ex.submit(run_one, vp, sd, staging_root, src_root, env): (vp, sd) for (vp, sd) in jobs}
                for fut in as_completed(fut2job):
                    vp, sd = fut2job[fut]
                    try:
                        status, info = fut.result()
                    except Exception as e:
                        failed += 1
                        failed_list.append((vp, f"Exception: {e}"))
                        pbar.write(f"[FAIL] {vp}")
                    else:
                        if status == "ok":
                            ok += 1
                        elif status == "skip":
                            pre_skipped.append(vp)
                        else:
                            failed += 1
                            failed_list.append((vp, info))
                            pbar.write(f"[FAIL] {vp}")
                    pbar.update(1)
                    pbar.set_postfix(ok=ok, fail=failed, skip=len(pre_skipped))
        # 汇总
        total = ok + failed + len(pre_skipped)
        print("\n==== 批处理汇总（并行） ====")
        print(f"总数: {total} | 成功: {ok} | 失败: {failed} | 跳过: {len(pre_skipped)}")
        if failed_list:
            print("\n失败清单：")
            for idx, (vp, err) in enumerate(failed_list, 1):
                print(f"[{idx}] {vp}\n--- 错误日志（截断） ---\n{err}\n--------------------------\n")
        # 清理 .staging（尽量清空临时目录）
        try:
            if os.path.isdir(staging_root):
                shutil.rmtree(staging_root, ignore_errors=True)
        except Exception:
            pass
        # 将汇总写入目标根目录日志
        try:
            summary_path = os.path.join(dst_root, 'batch_summary.log')
            with open(summary_path, 'w') as f:
                f.write(f"总数: {total} | 成功: {ok} | 失败: {failed} | 跳过: {len(pre_skipped)}\n")
                if pre_skipped:
                    f.write("\n跳过（已存在音频）：\n")
                    for vp in pre_skipped:
                        f.write(vp + "\n")
                if failed_list:
                    f.write("\n失败清单：\n")
                    for vp, err in failed_list:
                        f.write(f"{vp}\n--- 错误日志（截断） ---\n{err}\n--------------------------\n\n")
        except Exception:
            pass
        sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
