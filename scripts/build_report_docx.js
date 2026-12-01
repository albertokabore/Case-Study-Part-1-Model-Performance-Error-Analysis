// Convert scripts/report_source.md into reports/Credit_Risk_Case_Study_Report_Black_Text.docx.
//
// The Word report is generated from the Markdown report so the two can never
// disagree. Supports the Markdown subset report_source.md uses: headings, paragraphs
// with **bold** / *italic* / `code`, bullet and numbered lists, pipe tables,
// images and links.
//
// Usage:  npm install docx@9   (once, in any folder on NODE_PATH or here)
//         node scripts/build_report_docx.js
"use strict";

const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, Table, TableRow, TableCell,
  WidthType, BorderStyle, ShadingType, ImageRun, LevelFormat, PageNumber, Footer, Header,
  TableOfContents, PageBreak, ExternalHyperlink,
} = require("docx");

const ROOT = path.resolve(__dirname, "..");
const MD_PATH = path.join(ROOT, "scripts", "report_source.md");
const OUT_PATH = path.join(ROOT, "reports", "Credit_Risk_Case_Study_Report_Black_Text.docx");
const md = fs.readFileSync(MD_PATH, "utf8");
const authorBlock = md.match(/\*\*([^*\n]+)\*\*\r?\n\r?\n(PhD[^\r\n]+)\r?\n\r?\n(University[^\r\n]+)/);
if (!authorBlock) throw new Error("Report author and affiliation are missing");
const [, AUTHOR, PROGRAMME, UNIVERSITY] = authorBlock;

const FONT = "Calibri";
const PAGE_W = 12240, MARGIN = 1440;            // US Letter, 1" margins
const CONTENT_W = PAGE_W - 2 * MARGIN;          // 9360 DXA = 6.5"
const ACCENT = "000000", RULE = "BFBFBF", HEAD_FILL = "DCE6F1";

// ---------------------------------------------------------------- inline runs
function inlineRuns(text, base = {}) {
  base = { ...base, color: "000000" };
  const runs = [];
  // tokens: **bold**, *italic*, `code`, [text](url)
  const re = /(\*\*[^*]+\*\*|\*[^*\s][^*]*\*|`[^`]+`|\[[^\]]+\]\([^)]+\))/g;
  let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) runs.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    const t = m[0];
    if (t.startsWith("**")) runs.push(new TextRun({ text: t.slice(2, -2), bold: true, ...base }));
    else if (t.startsWith("`")) runs.push(new TextRun({ text: t.slice(1, -1), font: "Consolas", size: (base.size || 22) - 2, ...omit(base, ["font", "size"]) }));
    else if (t.startsWith("[")) {
      const lm = t.match(/^\[([^\]]+)\]\(([^)]+)\)$/);
      runs.push(new ExternalHyperlink({ link: lm[2], children: [new TextRun({ text: lm[1], style: "Hyperlink", ...base })] }));
    } else runs.push(new TextRun({ text: t.slice(1, -1), italics: true, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) runs.push(new TextRun({ text: text.slice(last), ...base }));
  return runs;
}
function omit(o, keys) { const r = { ...o }; keys.forEach((k) => delete r[k]); return r; }
// Superscript minus/exponent notation like 10⁻¹⁶ is already Unicode in the source; nothing to do.

// ---------------------------------------------------------------- images
function pngSize(buf) { return { w: buf.readUInt32BE(16), h: buf.readUInt32BE(20) }; }
function imageParagraphs(alt, rel) {
  const file = path.join(path.dirname(MD_PATH), rel);
  const data = fs.readFileSync(file);
  const { w, h } = pngSize(data);
  const maxW = 610; // px at 96 dpi ~ 6.35"
  const width = Math.min(maxW, w), height = Math.round((h / w) * width);
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 40 }, keepNext: true,
      children: [new ImageRun({ type: "png", data, transformation: { width, height }, altText: { title: alt, description: alt, name: alt } })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 },
      children: [new TextRun({ text: `Figure: ${alt}`, italics: true, size: 18, color: "000000" })] }),
  ];
}

// ---------------------------------------------------------------- tables
function splitRow(line) {
  return line.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
}
function buildTable(lines) {
  const header = splitRow(lines[0]);
  const aligns = splitRow(lines[1]).map((s) => (s.endsWith(":") && !s.startsWith(":") ? AlignmentType.RIGHT : AlignmentType.LEFT));
  const body = lines.slice(2).map(splitRow);
  const n = header.length;
  // column widths proportional to longest cell text (bounded)
  const lens = header.map((h, i) => Math.max(h.length, ...body.map((r) => (r[i] || "").replace(/\*\*/g, "").length)));
  const weights = lens.map((l) => Math.min(Math.max(l, 6), 48));
  const total = weights.reduce((a, b) => a + b, 0);
  let widths = weights.map((wt) => Math.floor((wt / total) * CONTENT_W));
  widths[n - 1] += CONTENT_W - widths.reduce((a, b) => a + b, 0);
  const border = { style: BorderStyle.SINGLE, size: 4, color: RULE };
  const borders = { top: border, bottom: border, left: border, right: border };
  const cell = (text, i, isHead) => new TableCell({
    width: { size: widths[i], type: WidthType.DXA }, borders,
    shading: isHead ? { fill: HEAD_FILL, type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 50, bottom: 50, left: 90, right: 90 },
    children: [new Paragraph({ alignment: isHead ? AlignmentType.LEFT : aligns[i],
      children: inlineRuns(text || "", { size: 18, bold: isHead || undefined }) })],
  });
  return new Table({
    width: { size: CONTENT_W, type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, children: header.map((h, i) => cell(h, i, true)) }),
      ...body.map((r) => new TableRow({ cantSplit: true, children: header.map((_, i) => cell(r[i], i, false)) }))],
  });
}

// ---------------------------------------------------------------- parse
function convert(md) {
  const lines = md.replace(/\r/g, "").split("\n");
  const out = [];
  let title = null, subtitle = null, i = 0, para = [];
  const flush = () => {
    if (para.length) { out.push(new Paragraph({ spacing: { after: 140 }, children: inlineRuns(para.join(" ")) })); para = []; }
  };
  while (i < lines.length) {
    const line = lines[i];
    if (i < 15 && [`**${AUTHOR}**`, PROGRAMME, UNIVERSITY].includes(line.trim())) { i++; continue; }
    if (/^# /.test(line)) { flush(); title = line.slice(2).trim(); i++; continue; }
    if (/^### /.test(line) && subtitle === null && out.length === 0) { flush(); subtitle = line.slice(4).trim(); i++; continue; }
    if (/^## /.test(line)) {
      flush();
      const text = line.slice(3).trim();
      if (text === "Abstract" || text === "1. Introduction" || text === "References") {
        // fresh page for the major front/back sections
        if (text !== "Abstract") out.push(new Paragraph({ children: [new PageBreak()] }));
      }
      out.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(text)] })); i++; continue;
    }
    if (/^### /.test(line)) { flush(); out.push(new Paragraph({ heading: HeadingLevel.HEADING_2, children: inlineRuns(line.slice(4).trim()) })); i++; continue; }
    if (/^!\[/.test(line)) { flush(); const m = line.match(/^!\[([^\]]*)\]\(([^)]+)\)/); out.push(...imageParagraphs(m[1], m[2])); i++; continue; }
    if (/^\|/.test(line)) {
      flush(); const tl = [];
      while (i < lines.length && /^\|/.test(lines[i])) tl.push(lines[i++]);
      out.push(buildTable(tl));
      out.push(new Paragraph({ spacing: { after: 120 }, children: [] }));
      continue;
    }
    if (/^\* /.test(line)) { flush(); out.push(new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 80 }, children: inlineRuns(line.slice(2).trim()) })); i++; continue; }
    const num = line.match(/^(\d+)\. (.*)$/);
    if (num) { flush(); out.push(new Paragraph({ numbering: { reference: `num${listId}`, level: 0 }, spacing: { after: 80 }, children: inlineRuns(num[2].trim()) })); i++;
      if (!(i < lines.length && /^\d+\. /.test(lines[i]))) listId++;
      continue; }
    if (line.trim() === "") { flush(); i++; continue; }
    if (/^<!--/.test(line)) throw new Error(`unfilled placeholder in report_source.md: ${line}`);
    para.push(line.trim()); i++;
  }
  flush();
  return { title, subtitle, body: out };
}
let listId = 0;

// ---------------------------------------------------------------- document
const { title, subtitle, body } = convert(md);
const numberingConfigs = [{ reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
  style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }];
for (let k = 0; k <= listId; k++) {
  numberingConfigs.push({ reference: `num${k}`, levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
    style: { paragraph: { indent: { left: 540, hanging: 300 } } } }] });
}

const cover = [
  new Paragraph({ spacing: { before: 2400, after: 240 }, alignment: AlignmentType.CENTER,
    children: [new TextRun({ text: title, bold: true, size: 48, color: ACCENT })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 600 },
    children: [new TextRun({ text: subtitle || "", size: 30, color: "000000" })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 120 },
    children: [new TextRun({ text: "Research Project Report", size: 24 })] }),
  ...[AUTHOR, PROGRAMME, UNIVERSITY].map((text) => new Paragraph({ alignment: AlignmentType.CENTER,
    spacing: { after: 120 }, children: [new TextRun({ text, size: 24 })] })),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 120 },
    children: [new TextRun({ text: "Dataset: Lending Club loan data 2007–2015 (Kaggle: ranadeep/credit-risk-dataset)", size: 22, color: "000000" })] }),
  new Paragraph({ children: [new PageBreak()] }),
  new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("Contents")] }),
  new TableOfContents("Contents", { hyperlink: true, headingStyleRange: "1-2" }),
  new Paragraph({ spacing: { before: 120 }, children: [new TextRun({ text: "(Right-click the table and choose Update Field if page numbers are not shown.)", italics: true, size: 18, color: "000000" })] }),
  new Paragraph({ children: [new PageBreak()] }),
];

// Drop the two front-matter paragraphs that the cover page already states.
const bodyNoFront = body;

const doc = new Document({
  creator: AUTHOR,
  title,
  description: "Credit risk model performance and error analysis",
  styles: {
    default: { document: { run: { font: FONT, size: 22, color: "000000" } } },
    characterStyles: [
      { id: "Hyperlink", name: "Hyperlink", basedOn: "DefaultParagraphFont", run: { color: "000000" } },
      { id: "FollowedHyperlink", name: "FollowedHyperlink", basedOn: "DefaultParagraphFont", run: { color: "000000" } },
    ],
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 32, bold: true, color: ACCENT },
        paragraph: { spacing: { before: 360, after: 160 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 26, bold: true, color: "000000" },
        paragraph: { spacing: { before: 240, after: 120 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: numberingConfigs },
  features: { updateFields: true },
  sections: [{
    properties: { page: { size: { width: PAGE_W, height: 15840 }, margin: { top: MARGIN, right: MARGIN, bottom: MARGIN, left: MARGIN } } },
    headers: { default: new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT,
      children: [new TextRun({ text: "Credit Risk Assessment – Model Performance & Error Analysis", size: 16, color: "000000" })] })] }) },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: ["Page ", PageNumber.CURRENT, " of ", PageNumber.TOTAL_PAGES], size: 18, color: "000000" })] })] }) },
    children: [...cover, ...bodyNoFront],
  }],
});

Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(OUT_PATH, buf); console.log("wrote", OUT_PATH); });
