// Track B build-time helpers: Fisher's iris flowers from data/iris.csv, the numbers in artifacts/classic_ml.json
// (tools/make_classic.py), and the browser's own methods (public/js/classic.js) run here so every page checks them.
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { ROOT } from "./data.js";

const read = f => fs.readFileSync(path.join(ROOT, f), "utf8");
export const C = JSON.parse(read("artifacts/classic_ml.json"));
const box = {}; box.window = box; vm.runInNewContext(read("web/public/js/classic.js"), box);
export const CL = box.CL;
/** 150 rows of [sepal length, sepal width, petal length, petal width, species 0/1/2, 1 if test] */
export const IRIS = read("data/iris.csv").trim().split("\n").slice(1).map(l => { const r = l.split(","); return [...r.slice(0, 4).map(Number), +r[4], r[5] === "test" ? 1 : 0]; });
export const SPECIES = ["setosa", "versicolor", "virginica"];
export const close = (a, b, tol = 1e-9) => { if (Math.abs(a - b) > tol * Math.max(1, Math.abs(b))) throw new Error(`browser ${a} differs from Python ${b}`); return a; };
export const f = (v, d = 4) => v.toFixed(d);
