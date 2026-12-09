"""Convierte REPORTE_REVISION.md en un documento LaTeX compilable (pdflatex).

Uso (desde cualquier carpeta):
  python docs-local/revision-oraculo-2d/scripts/06_md_to_latex.py
Genera docs-local/revision-oraculo-2d/REPORTE_REVISION.tex junto al Markdown.
Conversor específico para este reporte: encabezados, listas, tablas, bloques de código,
código en línea, negritas, matemáticas $...$ e imágenes. No modifica el Markdown.
"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
SRC = HERE / "REPORTE_REVISION.md"
OUT = HERE / "REPORTE_REVISION.tex"

# Símbolos Unicode -> LaTeX (texto y matemáticas).
UNI_MATH = {
    "≤": r"\le", "≥": r"\ge", "×": r"\times", "→": r"\to", "−": "-", "ρ": r"\rho",
    "φ": r"\phi", "α": r"\alpha", "μ": r"\mu", "Δ": r"\Delta", "≈": r"\approx",
    "±": r"\pm", "∞": r"\infty", "∈": r"\in", "β": r"\beta", "σ": r"\sigma",
    "λ": r"\lambda", "δ": r"\delta", "²": "^{2}", "≠": r"\neq", "∪": r"\cup", "∩": r"\cap",
}
TEXT_ESC = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_",
            "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def esc_text(s):
    out = []
    for ch in s:
        if ch in TEXT_ESC:
            out.append(TEXT_ESC[ch])
        elif ch in UNI_MATH:
            out.append("--" if ch == "−" and False else f"${UNI_MATH[ch]}$" if ch != "−" else "$-$")
        else:
            out.append(ch)
    return "".join(out)


def esc_code(s):
    s = "".join(UNI_MATH.get(c, c) if c in ("−",) else c for c in s)
    out = []
    for ch in s:
        if ch in TEXT_ESC:
            out.append(TEXT_ESC[ch])
        elif ch in UNI_MATH:
            out.append(f"${UNI_MATH[ch]}$")
        else:
            out.append(ch)
    # Permitir cortes de línea en rutas y nombres largos.
    body = "".join(out)
    for sep in ("/", r"\_", r"\textbackslash{}", "."):
        body = body.replace(sep, sep + r"\allowbreak{}")
    # El asterisco literal se codifica sin '*' para no confundirlo con marcas de cursiva.
    return r"\texttt{" + body.replace("*", r"\char42{}") + "}"


def fix_math(m):
    m = m.replace(r"\|", "|")
    # babel-spanish redefine \% y falla en modo matemático: se compone como texto.
    m = m.replace(r"\,\%", r"\,\text{\%}").replace(r"\%", r"\text{\%}") if r"\text{\%}" not in m else m
    for k, v in UNI_MATH.items():
        m = m.replace(k, v + (" " if v.startswith("\\") else ""))
    return "$" + m.replace("*", r"\ast ") + "$"


def inline(s):
    """Procesa código en línea, matemáticas, negritas y cursivas."""
    s = s.replace(r"\|", "|").replace(r"\*", "\x00AST\x00")  # asterisco escapado en Markdown
    # Enlaces Markdown: en el PDF se conserva solo el texto (las rutas relativas no sirven).
    s = re.sub(r"\[([^\]]+)\]\((?:[^()]|\([^)]*\))+\)", r"\1", s)
    parts = re.split(r"(`[^`]+`|\$[^$]+\$)", s)
    out = []
    for p in parts:
        if not p:
            continue
        if p.startswith("`") and p.endswith("`"):
            out.append(esc_code(p[1:-1]))
        elif p.startswith("$") and p.endswith("$") and len(p) > 1:
            out.append(fix_math(p[1:-1]))
        else:
            t = esc_text(p)
            t = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", t)
            t = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\\emph{\1}", t)
            t = t.replace("«", "<<").replace("»", ">>") if False else t
            out.append(t)
    res = "".join(out)
    # Negritas que envuelven código o matemáticas (cruzan segmentos).
    res = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", res)
    # Cursivas que envuelven código o matemáticas (cruzan segmentos).
    res = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\\emph{\1}", res)
    return res.replace("\x00AST\x00", r"\textasteriskcentered{}")


def split_row(line):
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    cells, cur, i, in_code, in_math = [], "", 0, False, False
    while i < len(line):
        c = line[i]
        if c == "\\" and i + 1 < len(line) and line[i + 1] == "|":
            cur += r"\|"
            i += 2
            continue
        if c == "`":
            in_code = not in_code
        elif c == "$" and not in_code:
            in_math = not in_math
        if c == "|" and not in_code and not in_math:
            cells.append(cur.strip())
            cur = ""
        else:
            cur += c
        i += 1
    cells.append(cur.strip())
    return cells


def table(lines):
    rows = [split_row(l) for l in lines]
    header, aligns, body = rows[0], rows[1], rows[2:]
    n = len(header)
    plain = lambda c: re.sub(r"[`*$\\]", "", c)
    lens = [max(len(plain(r[j])) if j < len(r) else 0 for r in [header] + body) for j in range(n)]
    lens = [min(max(l, 6), 70) for l in lens]
    total = sum(lens)
    wide = n >= 7 or total > 160
    usable = 0.97
    spec = []
    for j in range(n):
        w = usable * lens[j] / total
        right = aligns[j].strip().endswith(":") and not aligns[j].strip().startswith(":")
        al = r"\raggedleft\arraybackslash" if right else r"\raggedright\arraybackslash"
        spec.append(rf">{{{al}}}p{{\dimexpr{w:.3f}\linewidth-2\tabcolsep\relax}}")
    size = r"\scriptsize" if (n >= 6 or total > 120) else r"\footnotesize"
    out = []
    if wide:
        out.append(r"\begin{landscape}")
    out += [r"\begingroup" + size, r"\setlength{\tabcolsep}{3pt}", r"\renewcommand{\arraystretch}{1.15}",
            r"\begin{longtable}{" + "".join(spec) + "}", r"\toprule"]
    out.append(" & ".join(r"\textbf{" + inline(h) + "}" for h in header) + r" \\")
    out += [r"\midrule", r"\endhead"]
    for r in body:
        r = (r + [""] * n)[:n]
        out.append(" & ".join(inline(c) for c in r) + r" \\")
    out += [r"\bottomrule", r"\end{longtable}", r"\endgroup"]
    if wide:
        out.append(r"\end{landscape}")
    return out


PREAMBLE = r"""\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage[spanish,es-nodecimaldot,es-noshorthands]{babel}
\usepackage[margin=2.2cm]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{icomma}
\usepackage{booktabs,longtable,array}
\usepackage{pdflscape}
\usepackage{graphicx}
\usepackage{fancyvrb}
\usepackage{fvextra}
\usepackage{enumitem}
\usepackage{xcolor}
\usepackage[hidelinks]{hyperref}
\usepackage{microtype}
\setlist{itemsep=2pt,topsep=4pt}
\setlength{\parskip}{4pt}
\setlength{\parindent}{0pt}
\setcounter{tocdepth}{3}
\sloppy
\emergencystretch=3em
\DeclareUnicodeCharacter{00A0}{~}
\DeclareUnicodeCharacter{2013}{--}
\DeclareUnicodeCharacter{2014}{---}
\DeclareUnicodeCharacter{2264}{\ensuremath{\le}}
\DeclareUnicodeCharacter{2265}{\ensuremath{\ge}}
\DeclareUnicodeCharacter{2212}{\ensuremath{-}}
\DeclareUnicodeCharacter{00D7}{\ensuremath{\times}}
\DeclareUnicodeCharacter{2192}{\ensuremath{\to}}
\DeclareUnicodeCharacter{2248}{\ensuremath{\approx}}
\DeclareUnicodeCharacter{03C1}{\ensuremath{\rho}}
\DeclareUnicodeCharacter{03C6}{\ensuremath{\phi}}
\DeclareUnicodeCharacter{03B1}{\ensuremath{\alpha}}
\DeclareUnicodeCharacter{03BC}{\ensuremath{\mu}}
\DeclareUnicodeCharacter{0394}{\ensuremath{\Delta}}
\DeclareUnicodeCharacter{00B1}{\ensuremath{\pm}}
\DeclareUnicodeCharacter{2208}{\ensuremath{\in}}
\DeclareUnicodeCharacter{207B}{	extsuperscript{-}}
\DeclareUnicodeCharacter{00B9}{	extsuperscript{1}}
\DeclareUnicodeCharacter{2075}{	extsuperscript{5}}
\begin{document}
"""


def convert(md, standalone=True, img_prefix="", author=None):
    """Con standalone=False devuelve solo el cuerpo (sin preámbulo), omite el título H1 del
    Markdown y antepone img_prefix a las rutas de imágenes; sirve para documentos compuestos."""
    lines = md.splitlines()
    out, i = ([PREAMBLE] if standalone else []), 0
    list_stack = []  # (tipo, sangría)

    def close_lists(indent=-1):
        while list_stack and list_stack[-1][1] > indent:
            kind, _ = list_stack.pop()
            out.append(r"\end{itemize}" if kind == "ul" else r"\end{enumerate}")

    title_done = False
    meta = []
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        indent = len(line) - len(line.lstrip(" "))
        if stripped.startswith("```"):
            code = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code.append(lines[i].strip())
                i += 1
            code = [c.replace("−", "-") for c in code]
            out.append(r"\begin{Verbatim}[fontsize=\scriptsize,frame=single,framerule=0.3pt,"
                       r"breaklines,breakanywhere]")
            out += code
            out.append(r"\end{Verbatim}")
            i += 1
            continue
        if stripped.startswith("|") and i + 1 < len(lines) and re.match(r"^\|?\s*:?-{2,}", lines[i + 1].strip()):
            close_lists()
            block = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                block.append(lines[i])
                i += 1
            out += table(block)
            continue
        m = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m:
            close_lists()
            level, text = len(m.group(1)), m.group(2)
            if level == 1 and not title_done and not standalone:
                title_done = True  # el título lo pone el documento compuesto (\part)
                i += 1
                continue
            if level == 1 and not title_done:
                out.append(r"\title{\bfseries " + inline(text) + "}")
                title_done = True
                # Metadatos que siguen al título (líneas en negrita con doble espacio).
                j = i + 1
                while j < len(lines) and lines[j].strip() and not lines[j].strip().startswith("---"):
                    meta.append(inline(lines[j].strip()))
                    j += 1
                out.append(r"\author{" + (author or r"Revisión independiente --- campaña "
                                          r"\texttt{planar\_oracle\_suite\_20261125}") + "}")
                out.append(r"\date{2026-11-25}")
                out.append(r"\maketitle")
                out.append(r"\begin{small}" + r"\\ ".join(meta) + r"\end{small}")
                out.append(r"\tableofcontents\clearpage")
                i = j
                continue
            cmd = {1: "section", 2: "section", 3: "subsection", 4: "subsubsection"}[level]
            t = inline(text)
            out.append(rf"\{cmd}*{{{t}}}\addcontentsline{{toc}}{{{cmd}}}{{{t}}}")
            i += 1
            continue
        if stripped == "---":
            close_lists()
            i += 1
            continue
        m = re.match(r"^!\[(.*?)\]\((.*?)\)$", stripped)
        if m:
            close_lists()
            out += [r"\begin{figure}[htbp]\centering",
                    rf"\includegraphics[width=\linewidth,height=0.8\textheight,keepaspectratio]{{{img_prefix + m.group(2)}}}",
                    rf"\caption*{{{inline(m.group(1))}}}", r"\end{figure}"]
            i += 1
            continue
        m_ul = re.match(r"^(\s*)[-*]\s+(.*)$", line)
        m_ol = re.match(r"^(\s*)\d+\.\s+(.*)$", line)
        if m_ul or m_ol:
            kind = "ul" if m_ul else "ol"
            text = (m_ul or m_ol).group(2)
            if list_stack and indent < list_stack[-1][1]:
                close_lists(indent)
            if not list_stack or indent > list_stack[-1][1] or list_stack[-1][0] != kind:
                if list_stack and indent == list_stack[-1][1] and list_stack[-1][0] != kind:
                    close_lists(indent - 1)
                list_stack.append((kind, indent))
                out.append(r"\begin{itemize}" if kind == "ul" else r"\begin{enumerate}")
            out.append(r"\item " + inline(text))
            i += 1
            continue
        if not stripped:
            if list_stack:
                # Mantener la lista abierta si la siguiente línea no vacía sigue sangrada.
                j = i + 1
                while j < len(lines) and not lines[j].strip():
                    j += 1
                if j < len(lines) and (len(lines[j]) - len(lines[j].lstrip(" ")) > 0
                                       or re.match(r"^\s*([-*]|\d+\.)\s", lines[j])):
                    i += 1
                    continue
                close_lists()
            out.append("")
            i += 1
            continue
        if list_stack and indent == 0:
            close_lists()
        txt = inline(stripped)
        if line.endswith("  "):
            txt += r"\\"
        out.append(txt)
        i += 1
    close_lists()
    if standalone:
        out.append(r"\end{document}")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    OUT.write_text(convert(SRC.read_text(encoding="utf-8")), encoding="utf-8")
    print(OUT)
