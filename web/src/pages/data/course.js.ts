// docs/learn/data/course.js: the course map for pages Astro does not build (the original concept pages), so their
// sidebars show the real course and real progress (web/public/js/tb-attach.js). Generated from design/course.json.
import { course } from "../../lib/data.js";
import { packets, QUESTION } from "../../lib/journey.js";

export function GET() {
  const slim = course.tracks.map((t: any) => ({ key: t.key, name: t.name, colour: t.colour,
    lessons: t.lessons.map((l: any) => ({ id: l.id, title: l.title, kind: l.kind, href: l.href })) }));
  const journey = { question: QUESTION, stages: packets().stages };              // the journey bar on Track D's concept page
  return new Response(`window.COURSE = ${JSON.stringify({ tracks: slim, journey })};\n`, { headers: { "Content-Type": "text/javascript" } });
}
