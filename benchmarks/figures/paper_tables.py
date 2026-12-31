"""Full-measure, decimal-aligned tables for the two editions of the study."""

import re


def escape(s):
    return (
        str(s)
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("−", r"$-$")
        .replace("×", r"$\times$")
        .replace("#", r"\#")
    )


def number_column(cells):
    """Use tabular digits and invisible padding, preserving each reported precision."""
    pattern = re.compile(r"(-?[\d,]+)(\.\d+)?(?:e([+-]?\d+))?$")
    numbers = [pattern.fullmatch(s) for s in cells]
    if not any(numbers) or any(
        n is None and s != "—" for n, s in zip(numbers, cells)
    ):
        return None

    def pad(s):
        return r"\phantom{" + s + "}" if s else ""

    # Right-align mantissas before the point and align exponents in their own slot.
    left = max((n[1] for n in numbers if n), key=lambda v: len(v.replace(",", "")))
    decimals = max(len(n[2] or "") for n in numbers if n)
    exponents = [str(int(n[3])) for n in numbers if n and n[3]]
    width = len(left.replace(",", ""))
    out = []
    for n in numbers:
        if not n:
            out.append("—")
            continue
        integer, frac, exp = n.groups()
        frac = frac or ""
        digits = len(integer.replace(",", ""))
        cell = pad("0" * (width - digits) + "," * (left.count(",") - integer.count(",")))
        cell += integer + frac
        if decimals:
            cell += pad(("." if not frac else "") + "0" * (decimals - max(len(frac), 1)))
        if exponents:
            longest = max(exponents, key=len)
            if exp:
                e = str(int(exp))
                cell += r"\times 10^{" + e + pad("0" * (len(longest) - len(e))) + "}"
            else:
                cell += pad(r"\times 10^{" + longest + "}")
        out.append("$" + cell.replace(",", "{,}") + "$")
    return out


def table(title, source, headers, rows, *, groups=None, breaks=(), compact=False):
    """Share the type scale and text margins across operator and supplementary tables."""
    cols = []
    layout = ""
    for j, values in enumerate(zip(*rows, strict=True)):
        numeric = number_column(values) if j or headers[0] in ("N","P","Nodes","Ratio","Mix","Tau","Delta","Sources","Workers","Share %","Penalty") else None
        cols.append(numeric or list(map(escape, values)))
        layout += "c" if numeric else "l"
    body = []
    if groups:
        a,b = groups
        body += [
            r"&\multicolumn{4}{c}{\bfseries " + escape(a)
            + r"} &\multicolumn{4}{c}{\bfseries " + escape(b) + r"}\\",
            r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
        ]
    body.append(" & ".join(r"{\bfseries " + escape(h) + "}" for h in headers) + r"\\\midrule")
    for i, cells in enumerate(zip(*cols, strict=True)):
        if i in breaks:
            body.append(r"\addlinespace[2pt]\cmidrule{1-" + str(len(cols)) + r"}\addlinespace[1pt]")
        body.append(" & ".join(cells) + r"\\")
    return "\n".join([
        r"\par\medskip\begingroup",
        r"\captionof{table}{" + escape(title) + r"\hfill{\normalfont\footnotesize\color{codegray}\texttt{" + escape(source) + r"}}}",
        r"\setstretch{1}\setlength{\tabcolsep}{2.6pt}",
        r"\fontsize{9.1}{10.8}\selectfont\renewcommand{\arraystretch}{1.17}" if compact or len(rows)>=13 or len(headers)>7 else
        r"\fontsize{9.8}{11.8}\selectfont\renewcommand{\arraystretch}{1.23}",
        r"\noindent\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + layout + r"@{}}\toprule",
        *body,
        r"\bottomrule\end{tabular*}\par\endgroup",
    ])
