import "@vue-flow/core/dist/style.css";
import "@vue-flow/core/dist/theme-default.css";
import "@vue-flow/controls/dist/style.css";
import "@vue-flow/minimap/dist/style.css";
import "./fonts.css";
import "./page.css";
import "./flowsheet.css";
import FlowsheetCanvas from "./FlowsheetCanvas.vue";
import { readInOrder } from "./ordered.js";

export function install(app) {
  app.component("aquakin-flowsheet", FlowsheetCanvas);
  readInOrder(); // before the page is drawn, so before it asks Python anything
}
