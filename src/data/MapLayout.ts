export type NodeType = "home" | "center" | "gate" | "path";

export interface NodeLayout {
  x: number;
  y: number;
  type: NodeType;
}

const MapLayout: Record<string, NodeLayout> = {
  // Vertices
  "Blue Home": {x: 400, y: 80, type: "home"},
  "Green Home": {x: 90, y: 590, type: "home"},
  "Red Home": {x: 710, y: 590, type: "home"},

  // Center
  "Center": {x: 400, y: 410, type: "center"},

  // Between Blue Home and Center
  "Blue to Center": {x: 400, y: 230, type: "path"},

  // Between Green Home and Center
  "Green to Center": {x: 245, y: 500, type: "path"},

  // Between Red Home and Center
  "Red to Center": {x: 555, y: 500, type: "path"},

  // From Blue Home to Red Home: path, gate, path
  "B to R": {x: 478, y: 185, type: "path"},
  "Gate RB": {x: 555, y: 320, type: "gate"},
  "R to B": {x: 633, y: 455, type: "path"},

  // From Blue Home to Green Home: path, gate, path
  "B to G": {x: 322, y: 185, type: "path"},
  "Gate GB": {x: 245, y: 320, type: "gate"},
  "G to B": {x: 168, y: 455, type: "path"},

  // From Green Home to Red Home: path, gate, path
  "G to R": {x: 245, y: 590, type: "path"},
  "Gate RG": {x: 400, y: 590, type: "gate"},
  "R to G": {x: 555, y: 590, type: "path"},
};

export default MapLayout;
