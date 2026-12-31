// The G-code editor: CodeMirror with a colourless mode for Strand's language. Weight and brightness do the work of colour.
/* global CodeMirror */
import { esc } from './ui.js';

let ready = false;
function mode() {
  if (ready) return; ready = true;
  CodeMirror.defineSimpleMode('strand', {
    start: [
      { regex: /;\s*(?:LAYER|PRINT|CHANGE_LAYER)\b.*/, token: 'mark' },
      { regex: /;.*/, token: 'comment' }, { regex: /\([^)]*\)?/, token: 'comment' },
      { regex: /\b(?:WHILE|DO\s*\d*|END\s*\d*|IF|THEN|ELSE|ENDIF|GOTO|BEAD)\b/i, token: 'macro' },
      { regex: /\b(?:EQ|NE|GT|GE|LT|LE|AND|OR|XOR|MOD|SIN|COS|TAN|ASIN|ACOS|ATAN|SQRT|ABS|ROUND|FIX|FUP|FLOOR|CEIL|LN|EXP|SIGN|MIN|MAX|POW|NOISE|RND|PI)\b/i, token: 'fn' },
      { regex: /#\s*(?:<[^>]*>|\d+)/, token: 'var' },
      { regex: /G\s*0*[0]\b/i, token: 'go' }, { regex: /G\s*\d+(?:\.\d)?/i, token: 'g' }, { regex: /[MT]\s*\d+/i, token: 'm' }, { regex: /N\s*\d+/i, token: 'comment' },
      { regex: /E(?=[-+\d.[#])/i, token: 'e' }, { regex: /[XYZIJRFSPWHD](?=\s*[-+\d.[#])/i, token: 'ax' },
      { regex: /[-+]?\d*\.?\d+/, token: 'n' }, { regex: /[[\]=+*/,-]/, token: 'op' },
    ],
    meta: { lineComment: ';' },
  });
}

export class Editor {
  constructor(root, { onChange, onLine, onSelect, onRunTo }) {
    mode(); this.root = root; this.fixed = 0;
    const cm = this.cm = CodeMirror(root, { value: '', mode: 'strand', lineNumbers: true, styleActiveLine: true, gutters: ['cm-iss', 'CodeMirror-linenumbers'], indentUnit: 2, tabSize: 2, lineWrapping: false, viewportMargin: 30, maxHighlightLength: 400, inputStyle: 'contenteditable', spellcheck: false, extraKeys: { 'Ctrl-/': 'toggleComment', 'Cmd-/': 'toggleComment', Tab: (c) => c.replaceSelection('  '), 'Shift-Tab': false } });
    cm.on('change', (c, ch) => { if (!this.silent) onChange?.(ch); });
    cm.on('cursorActivity', () => { if (this.silent) return; const s = cm.listSelections()[0], a = Math.min(s.anchor.line, s.head.line), b = Math.max(s.anchor.line, s.head.line), many = cm.somethingSelected() && cm.getSelection().trim(); onSelect?.(many ? { from: a + 1, to: b + 1 } : null); if (cm.hasFocus()) onLine?.(a + 1, b + 1, !!many); });
    cm.on('focus', () => { if (!cm.somethingSelected()) { const l = cm.getCursor().line + 1; onLine?.(l, l, false); } });   // a click puts the cursor there first and the focus after it
    cm.on('gutterClick', (c, line) => { if (this.texts?.has(line)) this.widget(line); else onRunTo?.(line + 1); });
  }
  get value() { return this.cm.getValue(); }
  set(text, keep = false) {
    const cm = this.cm, at = cm.getScrollInfo(), cur = cm.getCursor(); this.silent = true; cm.setValue(text); cm.clearHistory(); if (keep) { cm.setCursor(cur, null, { scroll: false }); cm.scrollTo(at.left, at.top); } this.silent = false; this.exec = null; this.execH = null;
  }
  /** an edit that Ctrl+Z can take back */
  replace(text) { const cm = this.cm; this.silent = true; const at = cm.getScrollInfo(); cm.operation(() => cm.replaceRange(text, { line: 0, ch: 0 }, { line: cm.lastLine(), ch: cm.getLine(cm.lastLine()).length })); cm.scrollTo(at.left, at.top); this.silent = false; }
  // a program coming in: only what is new is added
  stream(add, whole) { const cm = this.cm, near = cm.getScrollInfo(), stick = near.top + near.clientHeight > near.height - 90; this.silent = true; if (whole) cm.setValue(add); else cm.replaceRange(add, CodeMirror.Pos(cm.lastLine())); this.silent = false; if (stick || whole) cm.scrollIntoView(CodeMirror.Pos(cm.lastLine()), 40); }
  setStreaming(on) { this.cm.setOption('readOnly', on ? 'nocursor' : false); this.root.classList.toggle('incoming', on); }

  widget(line) {
    this.widgets ||= new Map(); const w = this.widgets.get(line); if (w) { w.clear(); this.widgets.delete(line); return; }
    const i = this.texts.get(line), n = document.createElement('div'); n.className = `cm-say ${i.level}`; n.innerHTML = i.texts.map((t) => `<div>${esc(t)}</div>`).join(''); n.onclick = () => this.widget(line); this.widgets.set(line, this.cm.addLineWidget(line, n, { coverGutter: false, noHScroll: true }));
  }
  /** list: [{ line, level, text }] */
  issues(list) {
    const cm = this.cm; for (const w of this.widgets?.values() || []) w.clear(); this.widgets = new Map(); this.texts = new Map(); cm.clearGutter('cm-iss'); const rank = { fault: 3, warn: 2, note: 1 };
    for (const m of list) { const l = m.line - 1; if (!(l >= 0) || l >= cm.lineCount()) continue; const was = this.texts.get(l); if (!was) this.texts.set(l, { level: m.level, texts: [m.text] }); else { if (!was.texts.includes(m.text) && was.texts.length < 5) was.texts.push(m.text); if (rank[m.level] > rank[was.level]) was.level = m.level; } }
    cm.operation(() => { for (const [l, i] of this.texts) { const n = document.createElement('i'); n.className = `cm-mk ${i.level}`; n.title = i.texts.join('\n'); cm.setGutterMarker(l, 'cm-iss', n); } });
  }
  /** the line the clock stands on */
  run(line, scroll = true) {
    if (this.exec === line) return; const cm = this.cm; if (this.execH) cm.removeLineClass(this.execH, 'background', 'cm-run'); this.execH = null; this.exec = line; if (!line || line > cm.lineCount()) return;
    this.execH = cm.addLineClass(line - 1, 'background', 'cm-run'); if (scroll) this.show(line);
  }
  show(line) { const cm = this.cm, i = cm.getScrollInfo(), y = cm.heightAtLine(line - 1, 'local'); if (y < i.top + 24 || y > i.top + i.clientHeight - 48) cm.scrollTo(null, y - i.clientHeight / 2); }
  go(line, focus = true) { this.silent = true; this.cm.setCursor({ line: line - 1, ch: 0 }); this.silent = false; this.show(line); if (focus) this.cm.focus(); }
  flash(ranges) { const cm = this.cm, h = []; for (const [a, b] of ranges.slice(0, 40)) for (let l = a - 1; l < Math.min(b, a + 400) && l < cm.lineCount(); l++) h.push(cm.addLineClass(l, 'background', 'cm-new')); if (ranges[0]) this.show(ranges[0][0]); setTimeout(() => h.forEach((x) => cm.removeLineClass(x, 'background', 'cm-new')), 2400); }
  selection() { const s = this.cm.listSelections()[0]; if (!s || !this.cm.somethingSelected()) return null; const a = Math.min(s.anchor.line, s.head.line) + 1, b = Math.max(s.anchor.line, s.head.line) + 1; return { from: a, to: b, text: this.cm.getSelection() }; }
  clearSelection() { this.silent = true; this.cm.setCursor(this.cm.getCursor()); this.silent = false; }
  refresh() { this.cm.refresh(); }
}
