'use strict';

// Run after Markdown extraction: python scripts/check_math.py --json | node scripts/check_math.cjs
const fs = require('node:fs');
const {mathjax} = require('mathjax-full/js/mathjax.js');
const {TeX} = require('mathjax-full/js/input/tex.js');
const {SVG} = require('mathjax-full/js/output/svg.js');
const {liteAdaptor} = require('mathjax-full/js/adaptors/liteAdaptor.js');
const {RegisterHTMLHandler} = require('mathjax-full/js/handlers/html.js');
require('mathjax-full/js/input/tex/ams/AmsConfiguration.js');

const adaptor = liteAdaptor();
RegisterHTMLHandler(adaptor);
const document = mathjax.document('', {
    // Omit noundefined and noerrors: unknown commands must fail the build.
    InputJax: new TeX({
        packages: ['base', 'ams'],
        formatError(_jax, error) { throw error; }
    }),
    OutputJax: new SVG({fontCache: 'none'})
});

function render(formula, display) {
    if (!formula.trim()) throw new Error('Empty formula');
    const output = adaptor.outerHTML(document.convert(formula, {display}));
    if (/data-mjx-error|data-mml-node=["']merror["']|<merror\b/.test(output)) {
        throw new Error('MathJax produced an error element');
    }
    // With no font cache the glyphs are drawn inside each SVG.
    if (!/<svg\b/.test(output) || !/<(?:path|text|rect|line|polygon)\b/.test(output)) {
        throw new Error('MathJax produced no visible formula');
    }
}

const expressions = JSON.parse(fs.readFileSync(0, 'utf8'));
if (!Array.isArray(expressions) || !expressions.length) {
    throw new Error('No math expressions found');
}
expressions.forEach(({path, display, formula}, index) => {
    try {
        render(formula, display);
    } catch (error) {
        throw new Error(`${path}, expression ${index + 1}: ${error.message || error}\n${formula}`);
    }
});
console.log(`Rendered ${expressions.length} expressions with MathJax.`);
