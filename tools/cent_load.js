// Load web/public/js/centurion.js in Node (it is a browser script that reads window.Grad): returns window.CENT.
const fs = require("fs"), path = require("path");
module.exports = function load() {
  const w = { Grad: require("../docs/concepts/grad.js") };
  new Function("window", "globalThis", fs.readFileSync(path.join(__dirname, "../web/public/js/centurion.js"), "utf8"))(w, w);
  return w.CENT;
};
