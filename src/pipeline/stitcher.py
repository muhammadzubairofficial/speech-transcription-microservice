# src/pipeline/stitcher.py
# small utility to merge adjacent segments if needed
def merge_segments(segments, max_gap=0.3):
    if not segments:
        return segments
    merged = [segments[0].copy()]
    for s in segments[1:]:
        prev = merged[-1]
        if s["start"] - prev["end"] <= max_gap:
            prev["end"] = max(prev["end"], s["end"])
            prev["text"] = (prev.get("text","") + " " + s.get("text","")).strip()
        else:
            merged.append(s.copy())
    return merged
