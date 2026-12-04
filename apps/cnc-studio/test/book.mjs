// The shop book (agent/book): file format, entry fields, sources, the index, sizes and the entry count.
// node test/book.mjs [book folder]   (default: agent/book next to this test)
import { readFileSync, readdirSync, statSync, existsSync } from 'node:fs';
import { join, dirname, relative, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

let fails = 0;
const ok = (c, m) => { console.log(c ? 'ok  ' : 'FAIL', m); if (!c) fails++; };
const check = (problems, m) => ok(!problems.length, m + (problems.length ? `\n       ${problems.join('\n       ')}` : ''));

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const BOOK = process.argv[2] ? resolve(process.argv[2]) : join(ROOT, 'agent', 'book');
const MIN = 120, MAX = 180, MAX_BYTES = 100 * 1024;
const FIELDS = ['Rule', 'Why', 'In CNC Studio', 'Source'];
const FILIP = [
  "Don't run a face mill in the dead centre as that creates chatter.",
  'Use radial comp so if a part is over tolerance you can just adjust that.',
];

if (!existsSync(BOOK)) { ok(false, `book folder ${BOOK} exists`); process.exit(1); }
const walk = (dir) => readdirSync(dir, { withFileTypes: true }).flatMap((d) =>
  d.isDirectory() ? walk(join(dir, d.name)) : d.name.endsWith('.md') ? [join(dir, d.name)] : []);
const files = walk(BOOK)
  .map((p) => ({ rel: relative(BOOK, p).split(sep).join('/'), text: readFileSync(p, 'utf8'), bytes: statSync(p).size }))
  .sort((a, b) => a.rel.localeCompare(b.rel));
const index = files.find((f) => f.rel === 'INDEX.md');
const topics = files.filter((f) => f !== index);

// entries: one per `## ` line, up to the next one
const split = (text) => {
  const out = [];
  text.split(/\r?\n/).forEach((line, i) => {
    if (line.startsWith('## ')) out.push({ title: line.slice(3).trim(), line: i + 1, body: [] });
    else if (out.length) out[out.length - 1].body.push(line);
  });
  return out;
};
const field = (e, f) => e.body.map((l) => new RegExp(`^- \\*\\*${f}:\\*\\*(.*)$`).exec(l)).filter(Boolean).map((m) => m[1].trim());
for (const f of topics) f.entries = split(f.text);
const where = (f, e) => `${f.rel}: "${e.title}" (line ${e.line})`;

check(files.filter((f) => !f.text.startsWith('# ')).map((f) => `${f.rel} does not start with "# "`), 'every file starts with a "# " title');
check(files.filter((f) => f.bytes >= MAX_BYTES).map((f) => `${f.rel} is ${(f.bytes / 1024).toFixed(1)} KB`), `every file is under ${MAX_BYTES / 1024} KB`);

// the index: one line per file, `- path — what is in it`, nothing missing, nothing listed twice
{
  const problems = [];
  if (!index) problems.push('INDEX.md is missing');
  else {
    const listed = new Map();
    index.text.split(/\r?\n/).forEach((line, i) => {
      if (line.startsWith('## ')) problems.push(`INDEX.md line ${i + 1} is a "## " heading (the app splits files on "## " into entries)`);
      const m = /^- `?([^\s`]+\.md)`?(.*)$/.exec(line);
      if (!m) return;
      listed.set(m[1], (listed.get(m[1]) || 0) + 1);
      if (!/^ — \S/.test(m[2])) problems.push(`INDEX.md line ${i + 1}: expected "- ${m[1]} — <what is in it>"`);
      if (!files.some((f) => f.rel === m[1])) problems.push(`INDEX.md line ${i + 1} lists ${m[1]}, which does not exist`);
    });
    for (const [p, n] of listed) if (n > 1) problems.push(`INDEX.md lists ${p} ${n} times`);
    for (const f of topics) if (!listed.has(f.rel)) problems.push(`${f.rel} is not listed in INDEX.md`);
  }
  check(problems, 'INDEX.md lists every file once and no missing file');
}

// every entry: a title and Rule, Why, In CNC Studio, Source, once each and not empty
{
  const problems = [];
  for (const f of topics) {
    if (!f.entries.length) problems.push(`${f.rel} has no "## " entries`);
    for (const e of f.entries) {
      if (!e.title) problems.push(`${f.rel} line ${e.line}: entry without a title`);
      for (const name of FIELDS) {
        const v = field(e, name);
        if (!v.length) problems.push(`${where(f, e)} has no "- **${name}:**" line`);
        else if (v.length > 1) problems.push(`${where(f, e)} has ${v.length} "- **${name}:**" lines`);
        else if (!v[0]) problems.push(`${where(f, e)} has an empty "- **${name}:**" line`);
      }
    }
  }
  check(problems, `every entry has ${FIELDS.join(', ')}`);
}

// Source: one or more https URLs (separated by " | " or ", ") or Filip
{
  const https = (s) => { try { const u = new URL(s); return /^https:\/\/\S+$/.test(s) && u.protocol === 'https:' && u.hostname.includes('.'); } catch { return false; } };
  const problems = [];
  for (const f of topics) for (const e of f.entries) {
    const [v] = field(e, 'Source');
    if (!v) continue;
    const bad = v.split(/ \| |, /).filter((p) => p !== 'Filip' && !https(p));
    if (bad.length) problems.push(`${where(f, e)}: Source "${bad.join('", "')}" is not an https URL or Filip`);
  }
  check(problems, 'every Source is an https URL or Filip');
}

// no title twice in the whole book, whatever the case
{
  const seen = new Map(), problems = [];
  for (const f of topics) for (const e of f.entries) {
    if (!e.title) continue;
    const key = e.title.toLowerCase().replace(/\s+/g, ' ');
    const at = `${f.rel} line ${e.line}`;
    if (seen.has(key)) problems.push(`duplicate title "${e.title}": ${seen.get(key)} and ${at}`);
    else seen.set(key, at);
  }
  check(problems, 'no duplicate entry titles');
}

// Filip's two tricks, his sentences verbatim in a Rule line, By: Filip
{
  const tricks = topics.find((f) => f.rel === 'filip/tricks.md');
  const problems = [];
  if (!tricks) problems.push('filip/tricks.md is missing');
  else for (const s of FILIP) {
    const e = tricks.entries.find((x) => field(x, 'Rule').some((v) => v.includes(s)));
    if (!e) problems.push(`filip/tricks.md has no Rule line with "${s}"`);
    else if (!field(e, 'By').includes('Filip')) problems.push(`${where(tricks, e)} has no "- **By:** Filip" line`);
  }
  check(problems, "filip/tricks.md has Filip's two sentences verbatim");
}

const total = topics.reduce((n, f) => n + f.entries.length, 0);
ok(total >= MIN && total <= MAX, `${total} entries in all (want ${MIN}-${MAX})`);
console.log(`\nbook: ${topics.map((f) => `${f.rel} ${f.entries.length}`).join(', ')}; total ${total} entries in ${topics.length} files`);

console.log(fails ? `\n${fails} FAILED` : '\nall ok');
process.exit(fails ? 1 : 0);
