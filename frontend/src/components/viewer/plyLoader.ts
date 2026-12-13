import * as THREE from "three";
import { PLYLoader } from "three/examples/jsm/loaders/PLYLoader.js";

export interface CameraPoseEntry {
  image_id: number;
  frame: string;
  camera_id: number;
  camera_model: string;
  width: number;
  height: number;
  K: number[][];
  center_m: [number, number, number];
  R_cw: number[][];
  tvec_scaled: [number, number, number];
  s_i: number | null;
}

export interface CamerasJsonPayload {
  scale_s_star: number;
  num_cameras: number;
  cameras: CameraPoseEntry[];
}

export interface LoadedPointCloud {
  geometry: THREE.BufferGeometry;
  hasColors: boolean;
  pointCount: number;
  bounds: THREE.Box3;
  center: THREE.Vector3;
  sceneScale: number;
  defaultPointSize: number;
}

export async function loadPointCloudPly(
  url: string,
  onProgress?: (loadedRatio: number) => void,
): Promise<LoadedPointCloud> {
  const loader = new PLYLoader();
  const geometry = await new Promise<THREE.BufferGeometry>((resolve, reject) => {
    loader.load(
      url,
      (geom) => resolve(geom),
      (evt) => {
        if (onProgress && evt.lengthComputable && evt.total > 0) {
          onProgress(Math.min(1, evt.loaded / evt.total));
        }
      },
      (err) => {
        reject(
          err instanceof Error
            ? err
            : new Error("Failed to load 3D point cloud (.ply)."),
        );
      },
    );
  });

  const posAttr = geometry.getAttribute("position");
  if (!posAttr || posAttr.count === 0) {
    geometry.dispose();
    throw new Error("The reconstructed point cloud contains no 3D points.");
  }

  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();

  const bounds = (geometry.boundingBox ?? new THREE.Box3()).clone();
  const center = new THREE.Vector3();
  bounds.getCenter(center);

  const size = new THREE.Vector3();
  bounds.getSize(size);
  const diag = size.length();
  const sceneScale = Number.isFinite(diag) && diag > 1e-4 ? diag : 1.0;

  // Adapt default point size to both scene scale and point density.
  const densityFactor = Math.max(0.45, Math.min(1.4, 50 / Math.sqrt(posAttr.count)));
  const defaultPointSize = Math.max(
    0.004,
    Math.min(0.08, sceneScale * 0.006 * densityFactor),
  );

  return {
    geometry,
    hasColors: Boolean(geometry.getAttribute("color")),
    pointCount: posAttr.count,
    bounds,
    center,
    sceneScale,
    defaultPointSize,
  };
}

export async function loadCamerasJson(url: string): Promise<CameraPoseEntry[]> {
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`Could not load camera poses (HTTP ${resp.status}).`);
  }
  const data = (await resp.json()) as CamerasJsonPayload;
  return Array.isArray(data.cameras) ? data.cameras : [];
}
