"""Render prompt-level uncertainty for the three Uzbek estimates as standalone SVG."""

from math import ceil, floor


def intervals(groups, limit):
    stages = [("pilot", "Original"), ("additional", "Additional"), ("all", "Combined")]
    metrics = [("", "Word", "#91cfff"), ("char_", "Character", "#def665")]
    values = [0]
    for stage, _ in stages:
        stats = groups[stage]["uz"]
        for prefix, _, _ in metrics:
            values.extend(stats[prefix + "interval_pp"])
            values.append(stats[prefix + "reduction_pp"])
    step = 10
    while max(values) - min(values) > 7 * step:
        step *= 2
    lo = step * min(-1, floor(min(values) / step))
    hi = step * max(1, ceil(max(values) / step))

    def x(n):
        return round(221 + (n - lo) * 577 / (hi - lo), 2)

    def signed(n):
        return f"{n:+.3f}".replace("-", "−")

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 362" width="1040" height="362" role="img" aria-labelledby="title desc">',
        f'<title id="title">Uzbek error reduction at {limit} tokens</title>',
        '<desc id="desc">Automatic minus supplied language in percentage points. Lines show 95% paired bootstrap intervals. Positive values favor the supplied language.</desc>',
        '<rect width="1040" height="362" rx="14" fill="#141719"/>',
        '<g font-family="Arial, sans-serif" fill="#f2f4ed">',
        '<text x="27" y="39" font-size="24" font-weight="bold">Uzbek error reduction</text>',
        f'<text x="1013" y="38" text-anchor="end" font-size="16" fill="#ccd2d4">{limit} tokens · Auto minus Supplied · percentage points</text>',
        '<path d="M27 60H1013M27 157H1013M27 229H1013" stroke="#35383a"/>',
        '<g fill="#b0b6b7" font-size="16" text-anchor="middle">',
    ]
    for tick in range(lo, hi + step, step):
        color = "#b0b6b7" if tick == 0 else "#35383a"
        label = str(tick).replace("-", "−") if tick <= 0 else f"+{tick}"
        svg.append(f'<path d="M{x(tick)} 96V295" stroke="{color}"/>')
        svg.append(f'<text x="{x(tick)}" y="85">{label}</text>')
    svg.append("</g>")
    for index, (_, label, color) in enumerate(metrics):
        svg.append(
            f'<text x="{904 + index * 109}" text-anchor="end" y="85" font-size="16" fill="{color}">{label}</text>'
        )
    for i, (stage, label) in enumerate(stages):
        stats = groups[stage]["uz"]
        y = 122 + 72 * i
        svg.append(
            f'<text x="27" y="{y - 2}" font-size="20" font-weight="bold">{label}</text>'
        )
        svg.append(
            f'<text x="27" y="{y + 20}" font-size="16" fill="#b0b6b7">{stats["clips"]} recordings</text>'
        )
        for j, (prefix, metric, color) in enumerate(metrics):
            low, high = stats[prefix + "interval_pp"]
            point = stats[prefix + "reduction_pp"]
            a, b, m = x(low), x(high), x(point)
            svg.extend(
                [
                    f'<g fill="{color}">',
                    f"<title>{label} · {metric} error reduction {signed(point)} points, 95% interval {signed(low)} to {signed(high)}</title>",
                    f'<path d="M{a} {y}H{b}M{a} {y - 7}v14M{b} {y - 7}v14" stroke="{color}" stroke-width="3"/>',
                    f'<circle cx="{m}" cy="{y}" r="7" stroke="#141719" stroke-width="2"/>',
                    f'<text x="{904 + 109 * j}" y="{y + 6}" text-anchor="end" font-family="monospace" font-size="19">{signed(point)}</text>',
                    "</g>",
                ]
            )
    svg.extend(
        [
            '<path d="M27 305H1013" stroke="#35383a"/>',
            '<text x="27" y="339" font-size="17" fill="#ccd2d4">Lines show 95% paired bootstrap intervals.</text>',
            '<text x="1013" y="339" font-size="17" text-anchor="end" fill="#ccd2d4">Positive values favor supplying Uzbek.</text>',
            "</g></svg>",
        ]
    )
    return "\n".join(svg) + "\n"
