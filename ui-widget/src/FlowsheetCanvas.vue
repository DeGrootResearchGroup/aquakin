<script setup>
// The flowsheet canvas. Python owns the flowsheet: this component draws the
// `nodes` and `edges` it is given and reports *finished* edits as events
// (connect, move, remove, dropped, select). Dragging, panning, zooming and
// drawing a wire happen here in the browser, so they never wait on the server.
import { ref, watch, markRaw, onMounted, onBeforeUnmount, provide, computed } from "vue";
import { VueFlow, useVueFlow, MarkerType } from "@vue-flow/core";
import { Background } from "@vue-flow/background";
import { Controls } from "@vue-flow/controls";
import { MiniMap } from "@vue-flow/minimap";
import UnitNode from "./UnitNode.vue";
import RecycleEdge from "./RecycleEdge.vue";

const props = defineProps({
  nodes: { type: Array, default: () => [] },
  edges: { type: Array, default: () => [] },
  dragType: { type: String, default: "application/x-aquakin-unit" },
  // Changing this frames the whole flowsheet again (e.g. after opening a file).
  fitKey: { type: Number, default: 0 },
  // SVG markup by icon name, sent once; a node names its icon in data.icon.
  icons: { type: Object, default: () => ({}) },
});
provide("akIcons", computed(() => props.icons));
const emit = defineEmits(["connect", "move", "remove", "dropped", "select"]);

const flowId = "aquakin-flowsheet-" + Math.random().toString(36).slice(2);
const { screenToFlowCoordinate, fitView } = useVueFlow(flowId);
const nodeTypes = { unit: markRaw(UnitNode) };
const edgeTypes = { recycle: markRaw(RecycleEdge) };

function edgeView(e) {
  const recycle = e.data && e.data.recycle;
  return {
    ...e,
    type: recycle ? "recycle" : "smoothstep",
    animated: !!recycle,
    class: recycle ? "ak-recycle" : "",
    markerEnd: MarkerType.ArrowClosed,
    label: e.data && e.data.label,
    labelBgPadding: [6, 3],
    labelBgBorderRadius: 4,
  };
}

// Python's nodes and edges are applied to Vue Flow's store as a diff: new
// elements are added, missing ones removed, and existing ones updated in
// place. Replacing everything would rebuild every node (losing its measured
// size) and re-run edge creation against nodes not yet re-added.
const {
  addNodes, removeNodes, findNode, addEdges, removeEdges, findEdge, getNodes, getEdges,
  addSelectedNodes, addSelectedEdges, removeSelectedNodes, removeSelectedEdges, getSelectedNodes, getSelectedEdges,
} = useVueFlow(flowId);

// A plain click replaces the selection (Vue Flow otherwise keeps a node
// selected when an edge is clicked, and Delete then removes both).
function selectOnly(evt, nodes, edges) {
  if (evt && (evt.shiftKey || evt.metaKey || evt.ctrlKey)) return;
  removeSelectedNodes(getSelectedNodes.value.filter((n) => !nodes.includes(n)));
  removeSelectedEdges(getSelectedEdges.value.filter((e) => !edges.includes(e)));
}
const onEdgeClick = ({ event, edge }) => selectOnly(event, [], [edge]);
const onNodeClick = ({ event, node }) => selectOnly(event, [node], []);

let lastSelection = "[[],[]]";
const selectionKey = () =>
  JSON.stringify([getSelectedNodes.value.map((n) => n.id), getSelectedEdges.value.map((e) => e.id)]);

function syncNodes(list) {
  const want = new Set(list.map((n) => n.id));
  const stale = getNodes.value.filter((n) => !want.has(n.id)).map((n) => n.id);
  if (stale.length) removeNodes(stale);
  const fresh = [];
  for (const n of list) {
    const cur = findNode(n.id);
    if (!cur) fresh.push({ type: "unit", ...n, data: { ...n.data }, selected: !!n.selected });
    else {
      cur.data = { ...n.data };
      cur.selected = !!n.selected;
      if (!cur.dragging) cur.position = { ...n.position };
    }
  }
  if (fresh.length) addNodes(fresh);
  lastSelection = selectionKey();
}

function syncEdges(list) {
  const want = new Set(list.map((e) => e.id));
  const stale = getEdges.value.filter((e) => !want.has(e.id)).map((e) => e.id);
  if (stale.length) removeEdges(stale);
  const fresh = [];
  for (const e of list) {
    const view = edgeView(e);
    const cur = findEdge(e.id);
    if (!cur) fresh.push(view);
    else Object.assign(cur, { type: view.type, data: view.data, label: view.label, animated: view.animated, class: view.class });
  }
  if (fresh.length) addEdges(fresh);
  lastSelection = selectionKey();
}

// Nodes first: an edge to a new node needs the node in the store.
watch(() => props.nodes, (v) => syncNodes(v || []), { immediate: true, deep: true });
watch(() => props.edges, (v) => syncEdges(v || []), { immediate: true, deep: true });

// Keep the whole flowsheet in view until the user pans or zooms: refit once
// the nodes are measured and whenever the canvas is resized (the page lays
// out after the first fit, so a single fit frames the wrong width).
// A fit never enlarges past full size: framing one or two units would
// otherwise zoom far in, and every unit dropped next would land on them.
const FIT = { padding: 0.06, maxZoom: 1 };
const container = ref(null);
// Delete removes the selected units and wires wherever the page has focus
// (outside a text field). Backspace, the delete key of a Mac keyboard, removes
// only when pressed on the canvas: Vue Flow listens on the whole document, so
// a Backspace pressed in a dialog would otherwise remove what is selected
// behind it.
function isDeleteKey(e) {
  if (e.key === "Delete") return true;
  return e.key === "Backspace" && !!container.value && container.value.contains(e.target);
}
let autoFit = true;
let measured = false;
const refit = () => autoFit && measured && fitView(FIT);
function onNodesInitialized() {
  measured = true;
  refit();
}
function onMoveStart(e) {
  if (e && e.event) autoFit = false;
}
// The zoom buttons move the view without a pointer event: they too end the
// automatic framing, or the next refit undoes them. The fit button frames the
// flowsheet again and keeps it framed.
function stopAutoFit() {
  autoFit = false;
}
function startAutoFit() {
  autoFit = true;
}
watch(
  () => props.fitKey,
  () => {
    autoFit = true;
    setTimeout(refit, 150); // after the new nodes are measured
  }
);
let observer;
onMounted(() => {
  observer = new ResizeObserver(() => refit());
  observer.observe(container.value);
});
onBeforeUnmount(() => observer && observer.disconnect());

function onConnect(c) {
  emit("connect", {
    source: c.source,
    sourceHandle: c.sourceHandle,
    target: c.target,
    targetHandle: c.targetHandle,
  });
}

function onDragStop(evt) {
  emit("move", evt.nodes.map((n) => ({ id: n.id, position: { x: Math.round(n.position.x), y: Math.round(n.position.y) } })));
}

// Vue Flow removes deleted elements itself; report them so Python can follow.
// Only elements Python still has are reported, so the removals made while
// applying Python's own update (a rename, say) are not echoed back.
// Vue Flow reports a deleted unit and its wires as two changes; they are sent
// as one removal (so one Undo brings both back), once the current task is done.
const known = (list, id) => (list || []).some((x) => x.id === id);
let removal = null;
function queueRemoval(kind, ids) {
  if (!ids.length) return;
  if (!removal) {
    removal = { nodes: [], edges: [] };
    Promise.resolve().then(() => {
      const r = removal;
      removal = null;
      emit("remove", r);
    });
  }
  removal[kind].push(...ids);
}
function onNodesChange(changes) {
  queueRemoval("nodes", changes.filter((c) => c.type === "remove" && known(props.nodes, c.id)).map((c) => c.id));
}
function onEdgesChange(changes) {
  queueRemoval("edges", changes.filter((c) => c.type === "remove" && known(props.edges, c.id)).map((c) => c.id));
}

// Report the selection whenever Vue Flow's own selected lists change (a click,
// a box selection, a click on the empty pane), once per change. Python marks
// its selected unit in `nodes`; applying that (or removing a renamed node)
// resets the reference, so Python's own update is never reported back.
watch(
  () => [getSelectedNodes.value.map((n) => n.id), getSelectedEdges.value.map((e) => e.id)],
  ([nodes, edges]) => {
    const key = JSON.stringify([nodes, edges]);
    if (key === lastSelection) return;
    lastSelection = key;
    emit("select", { nodes, edges });
  }
);

function onDragOver(evt) {
  if (evt.dataTransfer.types.includes(props.dragType)) {
    evt.preventDefault();
    evt.dataTransfer.dropEffect = "copy";
  }
}
function onDrop(evt) {
  const kind = evt.dataTransfer.getData(props.dragType);
  if (!kind) return;
  evt.preventDefault();
  const p = screenToFlowCoordinate({ x: evt.clientX, y: evt.clientY });
  emit("dropped", { kind, position: { x: Math.round(p.x), y: Math.round(p.y) } });
}
</script>

<template>
  <div ref="container" class="ak-canvas" @dragover="onDragOver" @drop="onDrop">
    <VueFlow
      :id="flowId"
      :node-types="nodeTypes"
      :edge-types="edgeTypes"
      :delete-key-code="isDeleteKey"
      :snap-to-grid="true"
      :snap-grid="[10, 10]"
      :min-zoom="0.2"
      :max-zoom="2.5"
      @nodes-initialized="onNodesInitialized"
      @move-start="onMoveStart"
      @connect="onConnect"
      @edge-click="onEdgeClick"
      @node-click="onNodeClick"
      @node-drag-start="onNodeClick"
      @node-drag-stop="onDragStop"
      @nodes-change="onNodesChange"
      @edges-change="onEdgesChange"
    >
      <Background variant="lines" :gap="24" pattern-color="var(--ak-grid)" />
      <Controls position="bottom-left" :fit-view-params="FIT" @zoom-in="stopAutoFit" @zoom-out="stopAutoFit" @fit-view="startAutoFit" />
      <MiniMap position="bottom-right" :width="160" :height="100" mask-color="rgba(127, 127, 127, 0.18)" pannable zoomable :node-color="(n) => (n.data && n.data.colour) || '#888'" />
    </VueFlow>
  </div>
</template>
