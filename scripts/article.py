"""Regenerate foundations.tex for the mathematical supplement with Pandoc 3."""
import re
import subprocess
from pathlib import Path


def chapter(name):
    text = Path('docs', name + '.md').read_text()
    text = re.sub(r'\x60{3}math\n(.*?)\n\x60{3}', r'$$\n\1\n$$', text, flags=re.S)
    return text.replace('$' + chr(96), '$').replace(chr(96) + '$', '$')


def build():
    theory = chapter('theory').split('## 13.')[0]
    theory = '# Mathematical foundations\n\n' + theory[theory.index('## 1.'):]
    hedge = chapter('hedging').split('## 3.')[0]
    refs = chapter('references').split('## Verified bibliography')[1].split('## Reading')[0]
    md = theory + '\n# Appendix A. Financing a hedge\n\n' + hedge[hedge.index('## 1.'):]
    md += '\n# References\n\n' + refs
    md = re.sub(r'\[([^\]]+)\]\((?!https?://)[^)]+\)', r'\1', md)
    tex = subprocess.run(['pandoc', '-f', 'markdown+smart', '-t', 'latex', '--wrap=none'],
                         input=md, text=True, check=True, capture_output=True).stdout
    assert tex.count(r'\[') == md.count('$$') // 2
    tex = tex.replace(r'\section{Appendix', r'\clearpage\section{Appendix')
    tex = tex.replace(r'\section{References}', r'\clearpage\section{References}')
    Path('paper/foundations.tex').write_text(tex)


if __name__ == '__main__':
    build()
