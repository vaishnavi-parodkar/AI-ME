// Run with: npm test   (Node's built-in test runner, no dependencies)
import test from "node:test";
import assert from "node:assert/strict";
import { buildMarkdown, slugify } from "./exportChat.js";

const messages = [
  { role: "user", content: "Which projects?" },
  { role: "assistant", content: "Two projects.", cards: [
    { name: "Demo Chat", links: { github: "https://github.com/me/demo", live: "https://demo.example" } },
    { name: "No Links", links: {} },
    { name: "Evil", links: { github: "javascript:alert(1)" } },
  ] },
  { role: "assistant", content: "" },
];

test("markdown has title, date, Q/A and card links", () => {
  const md = buildMarkdown({ title: "Which projects?", name: "Test Person", date: new Date("2026-11-21T10:00:00Z"), messages });
  assert.match(md, /^# Which projects\?/);
  assert.match(md, /Exported 2026-11-21/);
  assert.match(md, /\*\*Q:\*\* Which projects\?/);
  assert.match(md, /\*\*A:\*\* Two projects\./);
  assert.match(md, /- Demo Chat: \[GitHub\]\(https:\/\/github.com\/me\/demo\), \[Live demo\]\(https:\/\/demo.example\)/);
  assert.match(md, /- No Links\n/);
});

test("unsafe URLs and empty messages are not exported", () => {
  const md = buildMarkdown({ title: "t", messages });
  assert.ok(!md.includes("javascript:"));
  assert.ok(md.includes("- Evil\n"));
  assert.equal((md.match(/\*\*A:\*\*/g) || []).length, 1);
});

test("slugify makes safe filenames", () => {
  assert.equal(slugify("Which projects? / now!"), "which-projects-now");
  assert.equal(slugify(""), "chat");
});
