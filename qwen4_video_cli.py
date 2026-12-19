"""Standalone CLI for Qwen4 (Basalt) local video evidence extraction and targeted reframing."""

from __future__ import annotations

import argparse
import base64
import gc
import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

for _candidate in (
    Path(__file__).resolve().parent / ".pylibs",
    Path.cwd() / ".pylibs",
):
    if _candidate.is_dir() and str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))
        break

import av  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

DEFAULT_API_URL = "http://127.0.0.1:18080/v1/chat/completions"
DEFAULT_MODEL = "qwen4-35b-a3b-basalt"


def _safe_display_path(target: Path, base_dir: Path | None = None) -> str:
    """Return a clean relative POSIX path without leaking host-specific absolute directories."""
    anchor = (base_dir or Path.cwd()).resolve()
    resolved = target.resolve()
    try:
        return Path(os.path.relpath(resolved, anchor)).as_posix()
    except ValueError:
        return resolved.name


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _stamp_header(im: Image.Image, label: str, fill_rgb: tuple[int, int, int] = (255, 255, 0)) -> Image.Image:
    header_h = 36
    w, h = im.size
    canvas = Image.new("RGB", (w, h + header_h), (0, 0, 0))
    canvas.paste(im, (0, header_h))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(26)
    draw.text((12, 4), label, fill=fill_rgb, font=font)
    return canvas


def _encode_image_data_url(image_path: Path) -> str:
    raw = image_path.read_bytes()
    ext = image_path.suffix.lower().lstrip(".")
    mime = "image/jpeg" if ext in {"jpg", "jpeg"} else f"image/{ext}"
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _call_basalt(
    api_url: str,
    model: str,
    content: list[dict],
    max_tokens: int,
) -> tuple[dict, float]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "thinking": False,
        "max_tokens": max_tokens,
        "stream": False,
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        api_url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=240) as resp:
            body = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Basalt HTTP {exc.code}: {err_body}") from exc
    return json.loads(body), round(time.perf_counter() - t0, 3)


def _parse_questions_file(questions_path: Path) -> dict:
    """Parse both A+B rubric files and direct T-field question files."""
    raw = questions_path.read_text(encoding="utf-8").strip()
    lines = raw.splitlines()

    stage_hint = ""
    a_lines: list[str] = []
    in_a = False
    for line in lines:
        s = line.strip()
        if s.startswith("A."):
            in_a = True
            a_lines.append(s[2:].strip())
            continue
        if s.startswith("B."):
            break
        if in_a and s:
            a_lines.append(s)
    if a_lines:
        stage_hint = "\n".join(a_lines)

    field_lines: list[tuple[str, str]] = []
    extra_rules: list[str] = []
    b_seen = any(line.strip().startswith("B.") for line in lines)
    in_b = not b_seen
    for line in lines:
        s = line.strip()
        if s.startswith("B."):
            in_b = True
            continue
        if not in_b or not s:
            continue
        if "|" in s:
            extra_rules.append(s)
            continue
        m = re.match(r"^(?:题目[：:]\s*)?(T\d+)[：:\.\s]+(.+)$", s)
        if m:
            field_lines.append((m.group(1), m.group(2).strip()))
        elif not s.startswith("只输出") and not s.startswith("请只根据"):
            extra_rules.append(s)

    if not field_lines:
        raise ValueError(f"No T-numbered questions found in {_safe_display_path(questions_path)}")

    return {
        "raw_text": raw,
        "stage_hint": stage_hint,
        "fields": field_lines,
        "extra_rules": "\n".join(extra_rules).strip(),
    }


def _sample_video_thumbnails(video_path: Path) -> tuple[list[dict], float, tuple[int, int], float]:
    samples: list[dict] = []
    size_wh = (1920, 1080)
    avg_rate = 30.0
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        size_wh = (stream.width, stream.height)
        avg_rate = float(stream.average_rate or 30.0)
        step = max(1, round(avg_rate * 0.2))
        time_base = float(stream.time_base)
        duration = float(stream.duration * time_base) if stream.duration else 0.0

        tw, th = (120, 160) if size_wh[1] > size_wh[0] else (160, 90)
        for idx, frame in enumerate(container.decode(video=0)):
            if idx % step != 0:
                continue
            pts = float(frame.pts * time_base) if frame.pts is not None else idx / avg_rate
            small = frame.reformat(width=tw, height=th, format="rgb24").to_ndarray().astype(np.float32)
            samples.append({"sample_idx": len(samples), "frame_idx": idx, "pts": pts, "rgb": small})

    if not duration and samples:
        duration = samples[-1]["pts"]
    return samples, duration, size_wh, avg_rate


def _frame_signature(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hist_parts = [np.histogram(rgb[:, :, c], bins=16, range=(0.0, 256.0))[0].astype(np.float32) for c in range(3)]
    hist = np.concatenate(hist_parts)
    hist /= max(float(hist.sum()), 1.0)
    h, w, _ = rgb.shape
    grid = rgb[: (h // 4) * 4, : (w // 4) * 4].reshape(4, h // 4, 4, w // 4, 3).mean(axis=(1, 3)).reshape(-1)
    return hist, grid


def _select_uniform_plus_peaks(
    samples: list[dict],
    duration: float,
    total_frames: int,
    uniform_frames: int,
) -> list[tuple[int, str]]:
    n = len(samples)
    if n == 0:
        raise ValueError("No video frames decoded.")

    sigs = [_frame_signature(s["rgb"]) for s in samples]
    score = np.zeros(n, dtype=np.float32)
    for i in range(1, n):
        h1 = float(np.sum(np.abs(sigs[i][0] - sigs[i - 1][0])))
        g1 = float(np.mean(np.abs(sigs[i][1] - sigs[i - 1][1]))) / 255.0
        d1 = h1 * 1.5 + g1 * 2.0
        j = max(0, i - 3)
        h3 = float(np.sum(np.abs(sigs[i][0] - sigs[j][0])))
        g3 = float(np.mean(np.abs(sigs[i][1] - sigs[j][1]))) / 255.0
        d3 = h3 * 1.5 + g3 * 2.0
        score[i] = max(d1, d3 * 0.85)

    nonzero = score[1:] if n > 1 else score
    med = float(np.median(nonzero))
    mad_dev = float(np.median(np.abs(nonzero - med)))
    threshold = max(0.18, med + 3.0 * max(mad_dev, 0.03))

    raw_peaks: list[tuple[int, float]] = []
    for i in range(1, n - 1):
        if score[i] >= threshold and score[i] >= score[i - 1] and score[i] >= score[i + 1]:
            raw_peaks.append((i, float(score[i])))
    if n >= 2 and score[-1] >= threshold and score[-1] > score[-2]:
        raw_peaks.append((n - 1, float(score[-1])))

    merged_peaks: list[tuple[int, float]] = []
    for idx, sc in raw_peaks:
        pts = samples[idx]["pts"]
        if merged_peaks and pts - samples[merged_peaks[-1][0]]["pts"] < 1.0:
            if sc > merged_peaks[-1][1]:
                merged_peaks[-1] = (idx, sc)
        else:
            merged_peaks.append((idx, sc))

    selected: dict[int, str] = {}
    anchor_count = min(uniform_frames, total_frames, n)
    start_t = min(0.2, duration * 0.1)
    end_t = max(start_t, duration - 0.5)
    for target_t in np.linspace(start_t, end_t, anchor_count):
        anchor_idx = min(range(n), key=lambda k: abs(samples[k]["pts"] - float(target_t)))
        selected.setdefault(anchor_idx, "uniform")

    ranked_peaks = sorted(merged_peaks, key=lambda item: item[1], reverse=True)

    def _far_enough(cand_idx: int, min_dist: float) -> bool:
        cand_pts = samples[cand_idx]["pts"]
        return all(abs(cand_pts - samples[existing]["pts"]) >= min_dist for existing in selected)

    for peak_idx, _ in ranked_peaks:
        if len(selected) >= total_frames:
            break
        after_idx = min(n - 1, peak_idx + 1)
        if after_idx not in selected and _far_enough(after_idx, 0.45):
            selected[after_idx] = f"after_cut@{samples[peak_idx]['pts']:.2f}s"
        if len(selected) >= total_frames:
            break
        before_idx = max(0, peak_idx - 2)
        if before_idx not in selected and _far_enough(before_idx, 0.45):
            selected[before_idx] = f"before_cut@{samples[peak_idx]['pts']:.2f}s"

    if len(selected) < total_frames:
        for peak_idx, _ in ranked_peaks:
            for cand_idx, tag in (
                (min(n - 1, peak_idx + 1), f"after_cut@{samples[peak_idx]['pts']:.2f}s"),
                (max(0, peak_idx - 2), f"before_cut@{samples[peak_idx]['pts']:.2f}s"),
            ):
                if len(selected) >= total_frames:
                    break
                if cand_idx not in selected and _far_enough(cand_idx, 0.25):
                    selected[cand_idx] = tag

    return [(idx, selected[idx]) for idx in sorted(selected.keys())]


def _render_contact_sheet(
    frame_entries: list[dict],
    frames_dir: Path,
    grid_path: Path,
    size_wh: tuple[int, int],
) -> None:
    cols = 4
    rows = (len(frame_entries) + cols - 1) // cols
    src_w, src_h = size_wh
    tile_w = 270 if src_h > src_w else 400
    tile_h = round(tile_w * (src_h / src_w))
    header_h = 34
    cell_h = tile_h + header_h
    pad = 8
    sheet = Image.new("RGB", (cols * tile_w + (cols + 1) * pad, rows * cell_h + (rows + 1) * pad), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    font = _load_font(24)

    for pos, entry in enumerate(frame_entries):
        r, c = divmod(pos, cols)
        x0 = pad + c * (tile_w + pad)
        y0 = pad + r * (cell_h + pad)
        draw.rectangle([x0, y0, x0 + tile_w, y0 + header_h], fill=(0, 0, 0))
        draw.text((x0 + 10, y0 + 4), entry["frame_id"], fill=(255, 255, 255), font=font)
        with Image.open(frames_dir / entry["filename"]) as im:
            sheet.paste(im.resize((tile_w, tile_h), Image.Resampling.LANCZOS), (x0, y0 + header_h))
    sheet.save(grid_path, format="JPEG", quality=90)


def _step_round1_prepare(
    video_path: Path,
    out_dir: Path,
    total_frames: int,
    uniform_frames: int,
) -> dict:
    t0 = time.perf_counter()
    cand_dir = out_dir / "round1_candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)
    for old in cand_dir.glob("F*.jpg"):
        old.unlink()

    samples, duration, size_wh, avg_rate = _sample_video_thumbnails(video_path)
    selected = _select_uniform_plus_peaks(samples, duration, total_frames, uniform_frames)
    target_indices = {samples[s_idx]["frame_idx"]: (s_idx, reason) for s_idx, reason in selected}

    decoded: dict[int, Image.Image] = {}
    with av.open(str(video_path)) as container:
        for idx, frame in enumerate(container.decode(video=0)):
            if idx in target_indices:
                decoded[idx] = frame.to_image()
                if len(decoded) == len(target_indices):
                    break

    entries: list[dict] = []
    for num, (s_idx, reason) in enumerate(selected, start=1):
        fid = f"F{num:02d}"
        sample = samples[s_idx]
        f_idx = sample["frame_idx"]
        fname = f"{fid}.jpg"
        decoded[f_idx].save(cand_dir / fname, format="JPEG", quality=95)
        entries.append(
            {
                "frame_id": fid,
                "filename": fname,
                "frame_idx": f_idx,
                "pts": round(sample["pts"], 3),
                "reason": reason,
            }
        )

    grid_path = out_dir / "round1_grid.jpg"
    _render_contact_sheet(entries, cand_dir, grid_path, size_wh)
    elapsed = round(time.perf_counter() - t0, 3)
    gaps = [round(b["pts"] - a["pts"], 3) for a, b in zip(entries, entries[1:])]

    manifest = {
        "video": _safe_display_path(video_path),
        "size_wh": list(size_wh),
        "fps": round(avg_rate, 3),
        "duration_seconds": round(duration, 3),
        "frame_count": len(entries),
        "max_gap_seconds": max(gaps) if gaps else 0.0,
        "prepare_seconds": elapsed,
        "grid_image": grid_path.name,
        "frames": entries,
    }
    (out_dir / "round1_frames.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    del samples, decoded
    gc.collect()
    return manifest


def _parse_stage_lines(reply: str, frame_map: dict[str, dict], frame_order: list[str]) -> list[dict]:
    parsed: list[dict] = []
    id_to_pos = {fid: idx for idx, fid in enumerate(frame_order)}
    pattern = re.compile(r"^\s*(S\d+)\s*\|\s*(F\d{2})\s*\|\s*(F\d{2})\s*\|\s*(.+?)\s*$")
    for line in reply.splitlines():
        m = pattern.match(line.strip())
        if not m:
            continue
        stage_id, first_fid, stable_fid, desc = m.groups()
        if first_fid not in frame_map or stable_fid not in frame_map:
            continue
        pos = id_to_pos[first_fid]
        pts_curr = frame_map[first_fid]["pts"]
        if pos > 0:
            prev_fid = frame_order[pos - 1]
            pts_prev = frame_map[prev_fid]["pts"]
            if 0 < (pts_curr - pts_prev) <= 1.8:
                time_text = f"{pts_prev:.2f}–{pts_curr:.2f}秒"
                midpoint = round(0.5 * (pts_prev + pts_curr), 3)
            else:
                time_text = f"{pts_curr:.2f}秒"
                midpoint = pts_curr
        else:
            time_text = f"{pts_curr:.2f}秒"
            midpoint = pts_curr

        parsed.append(
            {
                "stage_id": stage_id,
                "first_frame_id": first_fid,
                "stable_frame_id": stable_fid,
                "mapped_time_text": time_text,
                "mapped_midpoint": midpoint,
                "description": desc,
            }
        )
    return parsed


def _step_round1_stages(
    api_url: str,
    model: str,
    out_dir: Path,
    manifest: dict,
    stage_hint: str,
) -> dict:
    frame_map = {f["frame_id"]: f for f in manifest["frames"]}
    frame_order = [f["frame_id"] for f in manifest["frames"]]
    grid_path = out_dir / manifest["grid_image"]

    hint_line = f"补充要求：{stage_hint}\n" if stage_hint else ""
    prompt = (
        "这是一张按时间顺序排列的视频候选帧网格图，每格顶部黑条标有帧编号（如 F01、F02）。\n"
        "请只根据网格图中的画面回答下面问题：\n"
        "按顺序列出最多 6 个主要画面阶段。略过不到一秒的闪现过渡。\n"
        f"{hint_line}"
        "注意：同一页或连续推进/滚动的同一场景算作一个阶段，不要按动画进度拆成多个阶段；遇到风格或主题明显不同的新页面、新主题板块，应各自单列为新阶段，不要合并。\n"
        "不要输出秒数或时间估计，只能输出网格中的帧编号。\n"
        "每行严格使用格式：S编号 | 首现帧ID | 稳定帧ID | 画面内容\n"
        "其中「首现帧ID」是该阶段新画面第一次出现的帧编号，「稳定帧ID」是该阶段画面内容最完整清晰的代表帧编号。\n"
        "只输出这几行，不要多余说明。"
    )
    content = [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": _encode_image_data_url(grid_path)}}]
    resp, elapsed = _call_basalt(api_url, model, content, max_tokens=600)
    choice = resp["choices"][0]
    reply = choice["message"]["content"]
    stages = _parse_stage_lines(reply, frame_map, frame_order)
    res = {
        "model": model,
        "stage_query_seconds": elapsed,
        "finish_reason": choice.get("finish_reason"),
        "usage": resp.get("usage", {}),
        "raw_reply": reply,
        "stages": stages,
    }
    (out_dir / "round1_stages.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return res


def _step_round1_prepare_text(out_dir: Path, manifest: dict, stage_res: dict, max_dim: int = 960) -> dict:
    t0 = time.perf_counter()
    frame_map = {f["frame_id"]: f for f in manifest["frames"]}
    frame_order = [f["frame_id"] for f in manifest["frames"]]
    id_to_pos = {fid: idx for idx, fid in enumerate(frame_order)}

    cand_dir = out_dir / "round1_candidates"
    text_dir = out_dir / "round1_text_frames"
    text_dir.mkdir(parents=True, exist_ok=True)
    for old in text_dir.glob("*.jpg"):
        old.unlink()

    stages = stage_res["stages"]
    chosen: dict[str, str] = {}  # fid -> stage_id
    for st_idx, st in enumerate(stages):
        candidate_fids = [st["stable_frame_id"]]
        if st_idx == 0 and st["first_frame_id"] != st["stable_frame_id"]:
            candidate_fids.insert(0, st["first_frame_id"])
        if 0 < st_idx < len(stages) - 1:
            next_first = stages[st_idx + 1]["first_frame_id"]
            next_pos = id_to_pos.get(next_first, 0)
            if next_pos > 0:
                end_fid = frame_order[next_pos - 1]
                if end_fid != st["stable_frame_id"] and len(chosen) + len(candidate_fids) < 9:
                    candidate_fids.append(end_fid)
        for fid in candidate_fids:
            if fid in frame_map and fid not in chosen and len(chosen) < 9:
                chosen[fid] = st["stage_id"]

    # Fill remaining slots (up to 9) with midpoint frames of widest stage spans
    if len(chosen) < 9 and stages:
        spans: list[tuple[int, int, int, str]] = []
        for st_idx, st in enumerate(stages):
            s_pos = id_to_pos.get(st["first_frame_id"], 0)
            if st_idx + 1 < len(stages):
                e_pos = max(s_pos, id_to_pos.get(stages[st_idx + 1]["first_frame_id"], s_pos) - 1)
            else:
                e_pos = len(frame_order) - 1
            spans.append((e_pos - s_pos, s_pos, e_pos, st["stage_id"]))
        for _, s_pos, e_pos, st_id in sorted(spans, key=lambda x: x[0], reverse=True):
            if len(chosen) >= 9:
                break
            mid_pos = (s_pos + e_pos) // 2
            candidates = sorted(range(s_pos, e_pos + 1), key=lambda p: abs(p - mid_pos))
            for pos in candidates:
                fid = frame_order[pos]
                if fid not in chosen:
                    chosen[fid] = st_id
                    break

    images_meta: list[dict] = []
    for fid in sorted(chosen.keys(), key=lambda f: id_to_pos[f]):
        st_id = chosen[fid]
        src_path = cand_dir / frame_map[fid]["filename"]
        with Image.open(src_path) as im:
            w, h = im.size
            scale = min(1.0, max_dim / max(w, h))
            resized = im.resize((round(w * scale), round(h * scale)), Image.Resampling.LANCZOS) if scale < 1.0 else im.copy()
            stamped = _stamp_header(resized.convert("RGB"), fid)
            out_name = f"{st_id}_{fid}.jpg"
            stamped.save(text_dir / out_name, format="JPEG", quality=95)
            images_meta.append(
                {
                    "stage_id": st_id,
                    "frame_id": fid,
                    "pts": frame_map[fid]["pts"],
                    "filename": out_name,
                }
            )

    elapsed = round(time.perf_counter() - t0, 3)
    meta = {"text_prep_seconds": elapsed, "max_dim": max_dim, "images": images_meta}
    (out_dir / "round1_text_frames.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    gc.collect()
    return meta


def _parse_t_evidence_lines(reply: str, valid_fids: set[str]) -> dict[str, dict]:
    parsed: dict[str, dict] = {}
    for line in reply.splitlines():
        s = line.strip()
        m4 = re.match(r"^(T\d+)\s*\|\s*(.+?)\s*\|\s*(.+?)\s*\|\s*(.+?)\s*$", s)
        if m4:
            tid, ans, fid, reason = m4.groups()
            ans = ans.strip()
            fid = fid.strip()
            if ans != "未确认" and fid not in valid_fids:
                # Extract Fxx / Bxx token if model wrapped it in text
                mfid = re.search(r"(?<![A-Za-z0-9])([FB]\d{2})(?![0-9])", fid)
                fid = mfid.group(1) if (mfid and mfid.group(1) in valid_fids) else "无"
                if fid == "无":
                    ans = "未确认"
                    reason = f"未给出有效证据帧号: {reason}"
            parsed[tid] = {"answer": ans, "frame_id": fid, "reason": reason.strip()}
            continue
        m2 = re.match(r"^(T\d+)\s*\|\s*(.+?)\s*$", s)
        if m2:
            tid, ans = m2.groups()
            ans = ans.strip()
            parsed[tid] = {"answer": ans, "frame_id": "无", "reason": "模型未返回帧号列"}
    return parsed


def _step_round1_query_text(
    api_url: str,
    model: str,
    out_dir: Path,
    q_parsed: dict,
    text_meta: dict,
) -> dict:
    text_dir = out_dir / "round1_text_frames"
    fields_block = "\n".join(f"{tid} {desc}" for tid, desc in q_parsed["fields"])
    extra = f"\n{q_parsed['extra_rules']}\n" if q_parsed["extra_rules"] else "\n"
    prompt = (
        "请只根据下面按顺序提供的原片关键帧截图逐项抄录文字，每张图顶部黑条标有帧号。\n"
        "保留原文大小写、数字、空格、斜杠、冒号和标点。\n"
        "【严格证据要求】如果截图中未清楚出现对应画面或看不清文字，必须填「未确认」，严禁补猜或抓邻近无关标签凑数。\n\n"
        f"{fields_block}\n"
        f"{extra}"
        "每行严格使用四列格式：\n"
        "T编号 | 原文 | 帧号 | 简短理由\n"
        "未确认时写：T编号 | 未确认 | 无 | 原因"
    )
    content: list[dict] = [{"type": "text", "text": prompt}]
    for item in text_meta["images"]:
        content.append({"type": "image_url", "image_url": {"url": _encode_image_data_url(text_dir / item["filename"])}})

    resp, elapsed = _call_basalt(api_url, model, content, max_tokens=700)
    choice = resp["choices"][0]
    reply = choice["message"]["content"]
    valid_fids = {item["frame_id"] for item in text_meta["images"]}
    parsed = _parse_t_evidence_lines(reply, valid_fids)

    doc = {
        "model": model,
        "text_query_seconds": elapsed,
        "finish_reason": choice.get("finish_reason"),
        "usage": resp.get("usage", {}),
        "raw_reply": reply,
        "parsed": parsed,
    }
    (out_dir / "round1_text.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return doc


def _fallback_locate_window(
    desc: str,
    r1_reason: str,
    manifest: dict,
    stage_res: dict,
) -> dict | None:
    """Evidence-gated fallback localization when blind grid localization returns 无法定位."""
    frame_order = [f["frame_id"] for f in manifest["frames"]]
    frame_map = {f["frame_id"]: f for f in manifest["frames"]}
    id_to_pos = {fid: i for i, fid in enumerate(frame_order)}
    if not frame_order:
        return None

    stages = stage_res.get("stages", [])
    quoted = [q.strip() for q in re.findall(r"[「“`]([^」”`]{2,})[」”`]", desc) if q.strip()]
    ascii_tokens = [tok.lower() for tok in re.findall(r"[A-Za-z0-9_.-]{2,}", desc)]

    best_stage = None
    best_stage_idx = -1
    best_score = 0
    matched_clues: list[str] = []

    for idx, st in enumerate(stages):
        st_desc = st.get("description", "")
        st_low = st_desc.lower()
        sc = 0
        clues: list[str] = []
        for q in quoted:
            if q in st_desc:
                sc += 5
                clues.append(f"阶段{st['stage_id']}含「{q}」")
        for tok in ascii_tokens:
            if tok in st_low:
                sc += 3
                clues.append(f"阶段{st['stage_id']}含词 {tok}")
        if idx == len(stages) - 1 and any(k in desc for k in ("结尾", "片尾", "最后", "末段")):
            sc += 4
            clues.append(f"定位词匹配末段{st['stage_id']}")
        elif idx == 0 and any(k in desc for k in ("开头", "开场", "最初")):
            sc += 4
            clues.append(f"定位词匹配首段{st['stage_id']}")
        if sc > best_score:
            best_score = sc
            best_stage = st
            best_stage_idx = idx
            matched_clues = clues

    m_r1 = re.search(r"(?<![A-Za-z0-9])(F\d{2})(?![0-9])", r1_reason or "")
    r1_fid = m_r1.group(1) if (m_r1 and m_r1.group(1) in id_to_pos) else None
    if r1_fid:
        matched_clues.append(f"首轮拒绝理由引用候选帧{r1_fid}")

    if best_stage is None and r1_fid is None:
        return None

    last_fid = frame_order[-1]
    is_tail = (
        (best_stage is not None and best_stage_idx == len(stages) - 1)
        or (r1_fid == last_fid)
        or (
            best_stage is not None
            and r1_fid is not None
            and id_to_pos[r1_fid] >= id_to_pos.get(stages[-1]["first_frame_id"], len(frame_order))
        )
    )

    if is_tail and len(frame_order) >= 2:
        start_fid = frame_order[-2]
        end_fid = last_fid
        anchor_fid = r1_fid or last_fid
        t_start = float(frame_map[start_fid]["pts"])
        t_end = float(manifest.get("duration_seconds") or frame_map[end_fid]["pts"])
        matched_clues.append(f"末段兜底取最后两帧[{start_fid}..{end_fid}]至片尾{t_end:.2f}s")
    else:
        anchor_fid = r1_fid or best_stage.get("stable_frame_id") or best_stage.get("first_frame_id")
        if anchor_fid not in id_to_pos:
            return None
        pos = id_to_pos[anchor_fid]
        start_fid = frame_order[max(0, pos - 1)]
        end_fid = frame_order[min(len(frame_order) - 1, pos + 1)]
        t_start = float(frame_map[start_fid]["pts"])
        t_end = float(frame_map[end_fid]["pts"])
        matched_clues.append(f"围绕证据锚点{anchor_fid}包络[{start_fid}..{end_fid}]")

    return {
        "center_fid": anchor_fid,
        "start_fid": start_fid,
        "end_fid": end_fid,
        "t_start": t_start,
        "t_end": t_end,
        "evidence": "；".join(matched_clues),
    }


def _query_reframe_batches(
    api_url: str,
    model: str,
    ref_dir: Path,
    ref_frames: list[dict],
    tid: str,
    desc: str,
    extra_rules: str,
    reframe_step: float,
    batch_size: int,
    early_stop: bool,
    loc_s: float,
    prep_s: float,
) -> dict:
    extra_block = f"\n{extra_rules}\n" if extra_rules else "\n"
    q_prompt = (
        f"请只根据下面这组在可疑时间窗口内按 {reframe_step:.1f} 秒抽取的关键帧截图，回答此前未确认的字段：\n"
        f"{tid} {desc}\n"
        f"{extra_block}"
        "【严格证据要求】引用帧必须清楚展示对应画面与文字；未见或看不清必须填「未确认」，严禁补猜。\n"
        "严格只输出一行，格式为：\n"
        f"{tid} | 原文 | 帧号 | 简短理由\n"
        f"若未看到，输出：{tid} | 未确认 | 无 | 原因"
    )
    fmap_pts = {f["frame_id"]: f["pts"] for f in ref_frames}
    valid_ref_fids = set(fmap_pts.keys())
    planned_batch_count = (len(ref_frames) + batch_size - 1) // batch_size
    batches: list[dict] = []
    hits: list[dict] = []
    cum_query_s = 0.0
    early_stopped = False

    for start in range(0, len(ref_frames), batch_size):
        chunk = ref_frames[start : start + batch_size]
        content: list[dict] = [{"type": "text", "text": q_prompt}]
        for item in chunk:
            content.append({"type": "image_url", "image_url": {"url": _encode_image_data_url(ref_dir / item["filename"])}})

        resp, b_s = _call_basalt(api_url, model, content, max_tokens=260)
        choice = resp["choices"][0]
        reply = choice["message"]["content"]
        usage = resp.get("usage", {})
        parsed_map = _parse_t_evidence_lines(reply, valid_ref_fids)
        entry = parsed_map.get(tid, {"answer": "未确认", "frame_id": "无", "reason": "未解析出目标行"})
        cum_query_s += b_s
        cum_total = round(loc_s + prep_s + cum_query_s, 3)

        b_rec = {
            "batch_index": len(batches) + 1,
            "frame_ids": [c["frame_id"] for c in chunk],
            "pts_range": [chunk[0]["pts"], chunk[-1]["pts"]],
            "seconds": b_s,
            "cumulative_reframe_seconds": cum_total,
            "finish_reason": choice.get("finish_reason"),
            "prompt_tokens": usage.get("prompt_tokens"),
            "raw_reply": reply,
            "parsed": entry,
        }
        batches.append(b_rec)
        if entry["answer"] != "未确认" and entry["frame_id"] in valid_ref_fids:
            hits.append(
                {
                    "batch_index": b_rec["batch_index"],
                    "cumulative_reframe_seconds": cum_total,
                    "answer": entry["answer"],
                    "frame_id": entry["frame_id"],
                    "pts": fmap_pts.get(entry["frame_id"]),
                    "reason": entry["reason"],
                    "source_path": f"{ref_dir.name}/{entry['frame_id']}.jpg",
                }
            )
            if early_stop:
                distinct_answers = {h["answer"] for h in hits}
                distinct_batches = {h["batch_index"] for h in hits}
                distinct_frames = {h["frame_id"] for h in hits}
                if len(distinct_answers) == 1 and len(distinct_batches) >= 2 and len(distinct_frames) >= 2:
                    early_stopped = True
                    break

    return {
        "planned_batch_count": planned_batch_count,
        "batch_count": len(batches),
        "early_stop_enabled": early_stop,
        "early_stopped": early_stopped,
        "stopped_at_batch": len(batches),
        "saved_batches": planned_batch_count - len(batches),
        "reframe_query_seconds": round(cum_query_s, 3),
        "reframe_total_seconds": round(loc_s + prep_s + cum_query_s, 3),
        "hits": hits,
        "batches": batches,
    }


def _run_reframe_for_field(
    api_url: str,
    model: str,
    video_path: Path,
    out_dir: Path,
    manifest: dict,
    stage_res: dict,
    tid: str,
    desc: str,
    extra_rules: str,
    reframe_step: float,
    batch_size: int,
    early_stop: bool = False,
    r1_reason: str = "",
    force_locate_reply: str | None = None,
) -> dict:
    frame_order = [f["frame_id"] for f in manifest["frames"]]
    frame_map = {f["frame_id"]: f for f in manifest["frames"]}
    id_to_pos = {fid: i for i, fid in enumerate(frame_order)}
    grid_path = out_dir / manifest["grid_image"]
    size_wh = tuple(manifest["size_wh"])

    # 1. Blind center localization
    loc_prompt = (
        f"你在首轮抽帧里未能确认以下字段：\n{tid} {desc}\n\n"
        f"下面是首轮网格图（仅标有帧编号）与阶段摘要：\n{stage_res['raw_reply']}\n\n"
        "注意：该短暂目标在首轮网格里漏拍是正常的，你不需要在网格图里直接看到目标文字本身。\n"
        "请只根据网格图里的前后画面线索（例如哪一帧还在前一个状态、下一帧已切到后一个状态），指出最接近目标发生瞬间的单个「转场中心帧编号」（程序会自动向前后各扩一格包络抽帧）。\n"
        "不要猜测文字内容，也不要因网格中看不到目标文字就拒绝定位。严格按一行格式输出：\n"
        "中心帧ID | 定位理由\n"
        "只有在网格里完全找不到相关场景变化线索时，才输出：无法定位"
    )
    if force_locate_reply is not None:
        loc_reply = force_locate_reply.strip()
        loc_s = 0.0
    else:
        loc_content = [{"type": "text", "text": loc_prompt}, {"type": "image_url", "image_url": {"url": _encode_image_data_url(grid_path)}}]
        loc_resp, loc_s = _call_basalt(api_url, model, loc_content, max_tokens=260)
        loc_reply = loc_resp["choices"][0]["message"]["content"].strip()

    m_loc = re.search(r"(?<![A-Za-z0-9])(F\d{2})(?![0-9])", loc_reply)
    fallback_used = False
    fallback_evidence = None
    if "无法定位" in loc_reply or not m_loc or m_loc.group(1) not in id_to_pos:
        fb = _fallback_locate_window(desc=desc, r1_reason=r1_reason, manifest=manifest, stage_res=stage_res)
        if fb is None:
            res = {
                "field_id": tid,
                "located": False,
                "locate_fallback_used": False,
                "locate_fallback_evidence": None,
                "locate_seconds": loc_s,
                "reframe_prep_seconds": 0.0,
                "reframe_query_seconds": 0.0,
                "reframe_total_seconds": loc_s,
                "raw_locate_reply": loc_reply,
                "hits": [],
            }
            (out_dir / f"reframe_{tid}_result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
            return res
        fallback_used = True
        fallback_evidence = fb["evidence"]
        center_fid = fb["center_fid"]
        start_fid = fb["start_fid"]
        end_fid = fb["end_fid"]
        t_start = fb["t_start"]
        t_end = fb["t_end"]
        loc_reason = f"定位兜底：{fallback_evidence}"
    else:
        center_fid = m_loc.group(1)
        m_pipe = re.search(r"F\d{2}\s*\|\s*(.+)", loc_reply)
        loc_reason = m_pipe.group(1).strip() if m_pipe else loc_reply.replace("\n", " ").strip()
        c_pos = id_to_pos[center_fid]
        start_fid = frame_order[max(0, c_pos - 1)]
        end_fid = frame_order[min(len(frame_order) - 1, c_pos + 1)]
        t_start = frame_map[start_fid]["pts"]
        t_end = frame_map[end_fid]["pts"]

    # 2. Extract 0.1s aspect-aware crops across envelope window
    t0_prep = time.perf_counter()
    src_w, src_h = size_wh
    if src_h > src_w:
        crop_box = (int(0.05 * src_w), int(0.18 * src_h), int(0.95 * src_w), int(0.82 * src_h))
    else:
        crop_box = (0, 0, src_w, int(0.88 * src_h))

    ref_dir = out_dir / f"reframe_{tid}"
    ref_dir.mkdir(parents=True, exist_ok=True)
    for old in ref_dir.glob("*.jpg"):
        old.unlink()

    ref_frames: list[dict] = []
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        avg_rate = float(stream.average_rate or 30.0)
        tb = float(stream.time_base)
        step = max(1, round(avg_rate * reframe_step))
        for idx, frame in enumerate(container.decode(video=0)):
            pts = float(frame.pts * tb) if frame.pts is not None else idx / avg_rate
            if pts < t_start - 0.015:
                continue
            if pts > t_end + 0.015:
                break
            if idx % step != 0:
                continue
            fid = f"B{len(ref_frames) + 1:02d}"
            im = frame.to_image().crop(crop_box)
            cw, ch = im.size
            scale = min(1.0, 1024 / max(cw, ch))
            if scale < 1.0:
                im = im.resize((round(cw * scale), round(ch * scale)), Image.Resampling.LANCZOS)
            stamped = _stamp_header(im, fid)
            fname = f"{fid}.jpg"
            stamped.save(ref_dir / fname, format="JPEG", quality=95)
            ref_frames.append({"frame_id": fid, "frame_idx": idx, "pts": round(pts, 3), "filename": fname})
    prep_s = round(time.perf_counter() - t0_prep, 3)
    gc.collect()

    # 3. Full-window batched query (scans all batches by default)
    q_res = _query_reframe_batches(
        api_url=api_url,
        model=model,
        ref_dir=ref_dir,
        ref_frames=ref_frames,
        tid=tid,
        desc=desc,
        extra_rules=extra_rules,
        reframe_step=reframe_step,
        batch_size=batch_size,
        early_stop=early_stop,
        loc_s=loc_s,
        prep_s=prep_s,
    )

    res = {
        "field_id": tid,
        "located": True,
        "locate_fallback_used": fallback_used,
        "locate_fallback_evidence": fallback_evidence,
        "center_frame_id": center_fid,
        "envelope_frames": [start_fid, end_fid],
        "window_seconds": [t_start, t_end],
        "locate_reason": loc_reason,
        "raw_locate_reply": loc_reply,
        "crop_box": list(crop_box),
        "frame_count": len(ref_frames),
        "batch_size": batch_size,
        "locate_seconds": loc_s,
        "reframe_prep_seconds": prep_s,
        **q_res,
    }
    (out_dir / f"reframe_{tid}_result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return res


def run_pipeline(args: argparse.Namespace) -> None:
    video_path = Path(args.video).resolve()
    questions_path = Path(args.questions).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    q_parsed = _parse_questions_file(questions_path)

    # Round 1
    manifest = _step_round1_prepare(video_path, out_dir, args.total_frames, args.uniform_frames)
    stage_res = _step_round1_stages(args.api_url, args.model, out_dir, manifest, q_parsed["stage_hint"])
    text_meta = _step_round1_prepare_text(out_dir, manifest, stage_res)
    r1_text = _step_round1_query_text(args.api_url, args.model, out_dir, q_parsed, text_meta)

    r1_prep_s = round(manifest["prepare_seconds"] + text_meta["text_prep_seconds"], 3)
    r1_model_s = round(stage_res["stage_query_seconds"] + r1_text["text_query_seconds"], 3)
    r1_total_s = round(r1_prep_s + r1_model_s, 3)

    r1_frame_src = {item["frame_id"]: (out_dir / "round1_text_frames" / item["filename"], item["pts"]) for item in text_meta["images"]}
    r1_all_pts = {f["frame_id"]: f["pts"] for f in manifest["frames"]}

    # Targeted Reframe for unconfirmed fields
    reframe_results: dict[str, dict] = {}
    reframe_total_s = 0.0
    if not args.no_reframe:
        for tid, desc in q_parsed["fields"]:
            r1_entry = r1_text["parsed"].get(tid, {"answer": "未确认", "frame_id": "无", "reason": "未返回"})
            if r1_entry["answer"] == "未确认":
                ref_res = _run_reframe_for_field(
                    api_url=args.api_url,
                    model=args.model,
                    video_path=video_path,
                    out_dir=out_dir,
                    manifest=manifest,
                    stage_res=stage_res,
                    tid=tid,
                    desc=desc,
                    extra_rules=q_parsed["extra_rules"],
                    reframe_step=args.reframe_step,
                    batch_size=args.batch_size,
                    early_stop=args.early_stop,
                    r1_reason=r1_entry.get("reason", ""),
                )
                reframe_results[tid] = ref_res
                reframe_total_s += float(ref_res["reframe_total_seconds"])
    reframe_total_s = round(reframe_total_s, 3)

    # Collect cited evidence images and build unified result.json
    cited_dir = out_dir / "cited_evidence"
    cited_dir.mkdir(parents=True, exist_ok=True)
    for old in cited_dir.glob("*.jpg"):
        old.unlink()

    final_fields: list[dict] = []
    for tid, desc in q_parsed["fields"]:
        r1_entry = r1_text["parsed"].get(tid, {"answer": "未确认", "frame_id": "无", "reason": "未返回"})
        ref_res = reframe_results.get(tid)

        source_mode = "round1"
        final_ans = r1_entry["answer"]
        cited_fid = r1_entry["frame_id"]
        cited_pts = r1_all_pts.get(cited_fid) if cited_fid in r1_all_pts else None
        cited_reason = r1_entry["reason"]
        evidence_rel = None

        if r1_entry["answer"] != "未确认" and cited_fid in r1_frame_src:
            src_p, pts_val = r1_frame_src[cited_fid]
            cited_pts = pts_val
            dst_name = f"{tid}_{cited_fid}_{pts_val:.2f}s.jpg"
            shutil.copy2(src_p, cited_dir / dst_name)
            evidence_rel = f"cited_evidence/{dst_name}"
        elif ref_res and ref_res.get("hits"):
            hits_list = ref_res["hits"]
            # Prefer majority consensus answer across batches (settled text over single-frame mid-fade)
            counts: dict[str, int] = {}
            for h in hits_list:
                counts[h["answer"]] = counts.get(h["answer"], 0) + 1
            best_ans = max(counts.keys(), key=lambda a: (counts[a], -next(i for i, h in enumerate(hits_list) if h["answer"] == a)))
            chosen_hit = next(h for h in hits_list if h["answer"] == best_ans)
            source_mode = "reframe"
            final_ans = chosen_hit["answer"]
            cited_fid = chosen_hit["frame_id"]
            cited_pts = chosen_hit["pts"]
            cited_reason = chosen_hit["reason"]
            if chosen_hit.get("source_path"):
                src_ref = Path(chosen_hit["source_path"])
                if not src_ref.is_absolute():
                    src_ref = out_dir / src_ref
                if src_ref.exists():
                    dst_name = f"{tid}_{cited_fid}_{cited_pts:.2f}s.jpg"
                    shutil.copy2(src_ref, cited_dir / dst_name)
                    evidence_rel = f"cited_evidence/{dst_name}"

        final_fields.append(
            {
                "id": tid,
                "question": desc,
                "final_answer": final_ans,
                "source_mode": source_mode,
                "cited_frame_id": cited_fid,
                "cited_pts": cited_pts,
                "evidence_image": evidence_rel,
                "reason": cited_reason,
                "round1_answer": r1_entry["answer"],
                "reframe_summary": {
                    "triggered": ref_res is not None,
                    "locate_fallback_used": ref_res.get("locate_fallback_used") if ref_res else False,
                    "locate_fallback_evidence": ref_res.get("locate_fallback_evidence") if ref_res else None,
                    "envelope_frames": ref_res.get("envelope_frames") if ref_res else None,
                    "window_seconds": ref_res.get("window_seconds") if ref_res else None,
                    "first_hit_batch": ref_res["hits"][0]["batch_index"] if (ref_res and ref_res.get("hits")) else None,
                    "first_hit_cumulative_seconds": ref_res["hits"][0]["cumulative_reframe_seconds"] if (ref_res and ref_res.get("hits")) else None,
                    "early_stop_enabled": args.early_stop if ref_res else False,
                    "early_stopped": ref_res.get("early_stopped") if ref_res else False,
                    "stopped_at_batch": ref_res.get("stopped_at_batch") if ref_res else 0,
                    "planned_batch_count": ref_res.get("planned_batch_count") if ref_res else 0,
                    "saved_batches": ref_res.get("saved_batches") if ref_res else 0,
                    "batch_count": ref_res.get("batch_count") if ref_res else 0,
                    "reframe_total_seconds": ref_res.get("reframe_total_seconds") if ref_res else 0.0,
                },
            }
        )

    end_to_end_s = round(r1_total_s + reframe_total_s, 3)
    result_doc = {
        "video": _safe_display_path(video_path),
        "questions": _safe_display_path(questions_path),
        "model": args.model,
        "api_url": args.api_url,
        "round1_grid": "round1_grid.jpg",
        "round1_max_gap_seconds": manifest["max_gap_seconds"],
        "stages": stage_res["stages"],
        "fields": final_fields,
        "timing": {
            "round1_prep_seconds": r1_prep_s,
            "round1_model_seconds": r1_model_s,
            "round1_total_seconds": r1_total_s,
            "reframe_total_seconds": reframe_total_s,
            "end_to_end_seconds": end_to_end_s,
        },
        "usage": {
            "stage_call": stage_res["usage"],
            "round1_text_call": r1_text["usage"],
        },
    }
    (out_dir / "result.json").write_text(json.dumps(result_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"=== Qwen4 Video CLI Done -> {_safe_display_path(out_dir / 'result.json')} ===")
    print(f"Stages ({len(stage_res['stages'])}) | Round1={r1_total_s}s | Reframe={reframe_total_s}s | Total={end_to_end_s}s")
    for st in stage_res["stages"]:
        print(f"  {st['stage_id']} | {st['mapped_time_text']} | {st['description']}")
    for fld in final_fields:
        pts_s = f"{fld['cited_pts']:.2f}s" if fld["cited_pts"] is not None else "N/A"
        print(f"  {fld['id']} [{fld['source_mode']}@{fld['cited_frame_id']}={pts_s}]: {fld['final_answer']}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Local Qwen4 (Basalt) video evidence extraction & targeted reframe CLI"
    )
    parser.add_argument("--video", required=True, help="Path to local video file")
    parser.add_argument("--questions", required=True, help="Path to questions text file")
    parser.add_argument("--out-dir", required=True, help="Output directory")
    parser.add_argument("--api-url", default=DEFAULT_API_URL, help="Basalt OpenAI-compatible chat completions URL")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Basalt model alias")
    parser.add_argument("--total-frames", type=int, default=20, help="Round-1 total candidate frames (default: 20)")
    parser.add_argument("--uniform-frames", type=int, default=16, help="Round-1 uniform anchor frames (default: 16)")
    parser.add_argument("--reframe-step", type=float, default=0.1, help="Reframe sampling interval in seconds (default: 0.1)")
    parser.add_argument("--batch-size", type=int, default=6, help="Images per reframe query batch (default: 6)")
    parser.add_argument("--no-reframe", action="store_true", help="Disable automatic reframe on unconfirmed fields")
    parser.add_argument(
        "--early-stop",
        action="store_true",
        help="Experimental: stop reframing a field after 2 different batches cite 2 different valid frames with identical verbatim answers",
    )
    args = parser.parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
