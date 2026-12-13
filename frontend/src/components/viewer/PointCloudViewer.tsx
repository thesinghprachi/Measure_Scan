import React, { useCallback, useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { ErrorBanner } from "../ErrorBanner";
import { MeasurementList } from "./MeasurementList";
import {
  type CameraPoseEntry,
  loadCamerasJson,
  loadPointCloudPly,
} from "./plyLoader";
import {
  type MeasurementItem,
  type SpatialPointIndex,
  type Vec3,
  buildSpatialPointIndex,
  formatMeasurementLabel,
  pickNearestPointToRay,
  useMeasureTool,
} from "./useMeasureTool";

interface PointCloudViewerProps {
  jobId: string;
  pointcloudUrl: string;
  camerasUrl: string;
}

function flagColorHex(flag: MeasurementItem["flag"], highlighted: boolean): number {
  if (highlighted) return 0xffffff;
  if (flag === "High") return 0x38bdf8;
  if (flag === "Medium") return 0xfbbf24;
  return 0xf87171;
}

function buildCameraFrustumsGroup(
  cameras: CameraPoseEntry[],
  sceneScale: number,
): THREE.Group {
  const group = new THREE.Group();
  const markerRadius = Math.max(0.008, Math.min(0.05, sceneScale * 0.01));
  const frustumDepth = markerRadius * 2.8;
  const halfW = frustumDepth * 0.55;
  const halfH = frustumDepth * 0.75;

  const sphereGeom = new THREE.SphereGeometry(markerRadius * 0.45, 10, 10);
  const sphereMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8 });
  const lineMat = new THREE.LineBasicMaterial({ color: 0x7dd3fc });

  const frustumTemplate = new Float32Array([
    0, 0, 0, -halfW, -halfH, frustumDepth,
    0, 0, 0, halfW, -halfH, frustumDepth,
    0, 0, 0, halfW, halfH, frustumDepth,
    0, 0, 0, -halfW, halfH, frustumDepth,
    -halfW, -halfH, frustumDepth, halfW, -halfH, frustumDepth,
    halfW, -halfH, frustumDepth, halfW, halfH, frustumDepth,
    halfW, halfH, frustumDepth, -halfW, halfH, frustumDepth,
    -halfW, halfH, frustumDepth, -halfW, -halfH, frustumDepth,
  ]);
  const frustumGeom = new THREE.BufferGeometry();
  frustumGeom.setAttribute("position", new THREE.BufferAttribute(frustumTemplate, 3));

  for (const cam of cameras) {
    const camNode = new THREE.Group();
    camNode.position.set(cam.center_m[0], cam.center_m[1], cam.center_m[2]);

    // R_cw maps world -> camera, so R_wc = R_cw^T maps camera -> world.
    const r = cam.R_cw;
    const rotMat = new THREE.Matrix4().set(
      r[0][0], r[1][0], r[2][0], 0,
      r[0][1], r[1][1], r[2][1], 0,
      r[0][2], r[1][2], r[2][2], 0,
      0, 0, 0, 1,
    );
    camNode.quaternion.setFromRotationMatrix(rotMat);

    camNode.add(new THREE.Mesh(sphereGeom, sphereMat));
    camNode.add(new THREE.LineSegments(frustumGeom, lineMat));
    group.add(camNode);
  }

  return group;
}

export const PointCloudViewer: React.FC<PointCloudViewerProps> = ({
  jobId,
  pointcloudUrl,
  camerasUrl,
}) => {
  const mountRef = useRef<HTMLDivElement>(null);
  const labelRefs = useRef<Map<string, HTMLDivElement>>(new Map());

  const [loading, setLoading] = useState<boolean>(true);
  const [loadProgress, setLoadProgress] = useState<number>(0);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [pointCount, setPointCount] = useState<number>(0);
  const [cameraCount, setCameraCount] = useState<number>(0);

  const [showCameras, setShowCameras] = useState<boolean>(true);
  const [showHelpers, setShowHelpers] = useState<boolean>(true);
  const [pointSize, setPointSize] = useState<number>(0.015);
  const [pointSizeBounds, setPointSizeBounds] = useState<{ min: number; max: number; step: number }>({
    min: 0.002,
    max: 0.1,
    step: 0.002,
  });

  const {
    measureMode,
    toggleMeasureMode,
    pendingPoint,
    measuring,
    measureError,
    measurements,
    hoveredId,
    setHoveredId,
    handlePointPicked,
    cancelPending,
    deleteMeasurement,
  } = useMeasureTool(jobId);

  // Refs for syncing Three.js objects without tearing down the WebGL context.
  const sceneRootRef = useRef<THREE.Group | null>(null);
  const pointsMaterialRef = useRef<THREE.PointsMaterial | null>(null);
  const camerasGroupRef = useRef<THREE.Group | null>(null);
  const helpersGroupRef = useRef<THREE.Group | null>(null);
  const measureGroupRef = useRef<THREE.Group | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const positionsRef = useRef<Float32Array | null>(null);
  const spatialIndexRef = useRef<SpatialPointIndex | null>(null);
  const sceneScaleRef = useRef<number>(1.0);
  const fitViewFnRef = useRef<(() => void) | null>(null);

  const measureModeRef = useRef(measureMode);
  measureModeRef.current = measureMode;
  const handlePointPickedRef = useRef(handlePointPicked);
  handlePointPickedRef.current = handlePointPicked;
  const measurementsRef = useRef(measurements);
  measurementsRef.current = measurements;

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    let disposed = false;
    setLoading(true);
    setLoadProgress(0);
    setLoadError(null);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x090f1d);

    const width = Math.max(320, container.clientWidth);
    const height = Math.max(360, container.clientHeight);

    const camera = new THREE.PerspectiveCamera(55, width / height, 0.01, 500);
    cameraRef.current = camera;

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height);
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.screenSpacePanning = true;
    controlsRef.current = controls;

    // Flip COLMAP Y-down/Z-forward into Three.js Y-up via rigid PI rotation around X.
    const sceneRoot = new THREE.Group();
    sceneRoot.rotation.x = Math.PI;
    scene.add(sceneRoot);
    sceneRootRef.current = sceneRoot;

    const measureGroup = new THREE.Group();
    sceneRoot.add(measureGroup);
    measureGroupRef.current = measureGroup;

    let pointsGeom: THREE.BufferGeometry | null = null;
    let pointsMat: THREE.PointsMaterial | null = null;

    const fitCameraToBounds = (boxWorld: THREE.Box3, scale: number) => {
      const center = new THREE.Vector3();
      const size = new THREE.Vector3();
      boxWorld.getCenter(center);
      boxWorld.getSize(size);
      const radius = Math.max(size.length() * 0.5, 0.25);

      const fovRad = THREE.MathUtils.degToRad(camera.fov);
      const dist = (radius / Math.sin(fovRad * 0.5)) * 0.85;
      camera.near = Math.max(0.002, scale * 0.002);
      camera.far = Math.max(100, scale * 40);
      camera.position.set(
        center.x + dist * 0.45,
        center.y + dist * 0.35,
        center.z + dist * 0.85,
      );
      camera.updateProjectionMatrix();
      controls.target.copy(center);
      controls.minDistance = Math.max(0.02, scale * 0.02);
      controls.maxDistance = Math.max(20, scale * 15);
      controls.update();
    };

    Promise.all([
      loadPointCloudPly(pointcloudUrl, (ratio) => {
        if (!disposed) setLoadProgress(ratio);
      }),
      loadCamerasJson(camerasUrl).catch(() => [] as CameraPoseEntry[]),
    ])
      .then(([loaded, cameras]) => {
        if (disposed) {
          loaded.geometry.dispose();
          return;
        }

        pointsGeom = loaded.geometry;
        pointsMat = new THREE.PointsMaterial({
          size: loaded.defaultPointSize,
          vertexColors: loaded.hasColors,
          color: loaded.hasColors ? 0xffffff : 0x94a3b8,
          sizeAttenuation: true,
        });
        pointsMaterialRef.current = pointsMat;

        const pts = new THREE.Points(pointsGeom, pointsMat);
        sceneRoot.add(pts);

        const posAttr = pointsGeom.getAttribute("position") as THREE.BufferAttribute;
        const posArr = new Float32Array(posAttr.array as ArrayLike<number>);
        positionsRef.current = posArr;
        spatialIndexRef.current = buildSpatialPointIndex(posArr, {
          min: [loaded.bounds.min.x, loaded.bounds.min.y, loaded.bounds.min.z],
          max: [loaded.bounds.max.x, loaded.bounds.max.y, loaded.bounds.max.z],
        });
        sceneScaleRef.current = loaded.sceneScale;

        setPointCount(loaded.pointCount);
        setPointSize(loaded.defaultPointSize);
        setPointSizeBounds({
          min: Math.max(0.001, loaded.defaultPointSize * 0.2),
          max: loaded.defaultPointSize * 4.5,
          step: Math.max(0.0005, loaded.defaultPointSize * 0.05),
        });

        // Camera markers
        const camGroup = buildCameraFrustumsGroup(cameras, loaded.sceneScale);
        camGroup.visible = showCameras;
        sceneRoot.add(camGroup);
        camerasGroupRef.current = camGroup;
        setCameraCount(cameras.length);

        // Scale grid and axes in meters (in world space under scene bounds).
        const worldBox = loaded.bounds.clone();
        sceneRoot.updateMatrixWorld(true);
        worldBox.applyMatrix4(sceneRoot.matrixWorld);

        const helpersGroup = new THREE.Group();
        const gridSpan = Math.max(1, Math.ceil(loaded.sceneScale * 1.4));
        const grid = new THREE.GridHelper(gridSpan, gridSpan * 2, 0x38bdf8, 0x1e293b);
        const worldCenter = new THREE.Vector3();
        worldBox.getCenter(worldCenter);
        grid.position.set(worldCenter.x, worldBox.min.y, worldCenter.z);
        helpersGroup.add(grid);

        const axes = new THREE.AxesHelper(Math.max(0.25, Math.min(1.5, loaded.sceneScale * 0.25)));
        axes.position.set(worldCenter.x, worldBox.min.y + 0.002, worldCenter.z);
        helpersGroup.add(axes);
        helpersGroup.visible = showHelpers;
        scene.add(helpersGroup);
        helpersGroupRef.current = helpersGroup;

        fitCameraToBounds(worldBox, loaded.sceneScale);
        fitViewFnRef.current = () => fitCameraToBounds(worldBox, loaded.sceneScale);
        setLoading(false);
      })
      .catch((err) => {
        if (disposed) return;
        setLoadError(
          err instanceof Error ? err.message : "Failed to load 3D reconstruction.",
        );
        setLoading(false);
      });

    // Pointer click-to-pick (only when pointer did not drag > 5px).
    const raycaster = new THREE.Raycaster();
    let downX = 0;
    let downY = 0;

    const onPointerDown = (evt: PointerEvent) => {
      downX = evt.clientX;
      downY = evt.clientY;
    };

    const onPointerUp = (evt: PointerEvent) => {
      if (!measureModeRef.current) return;
      if (evt.button !== 0) return;
      const moveDist = Math.hypot(evt.clientX - downX, evt.clientY - downY);
      if (moveDist > 5) return;

      const positions = positionsRef.current;
      const spatialIndex = spatialIndexRef.current;
      if (!positions || !spatialIndex) return;

      const rect = renderer.domElement.getBoundingClientRect();
      const ndc = new THREE.Vector2(
        ((evt.clientX - rect.left) / rect.width) * 2 - 1,
        -((evt.clientY - rect.top) / rect.height) * 2 + 1,
      );

      raycaster.setFromCamera(ndc, camera);
      const threshold = Math.max(0.01, sceneScaleRef.current * 0.025);
      raycaster.params.Points.threshold = threshold;

      sceneRoot.updateMatrixWorld(true);
      const invMat = sceneRoot.matrixWorld.clone().invert();
      const localOrigin = raycaster.ray.origin.clone().applyMatrix4(invMat);
      const localDir = raycaster.ray.direction
        .clone()
        .transformDirection(invMat)
        .normalize();

      const hit = pickNearestPointToRay(
        positions,
        [localOrigin.x, localOrigin.y, localOrigin.z],
        [localDir.x, localDir.y, localDir.z],
        threshold,
        spatialIndex,
      );
      if (hit) {
        void handlePointPickedRef.current(hit.point);
      }
    };

    renderer.domElement.addEventListener("pointerdown", onPointerDown);
    renderer.domElement.addEventListener("pointerup", onPointerUp);

    const resizeObserver = new ResizeObserver(() => {
      if (!container || disposed) return;
      const w = Math.max(320, container.clientWidth);
      const h = Math.max(360, container.clientHeight);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
    resizeObserver.observe(container);

    let rafId = 0;
    const tmpVec = new THREE.Vector3();
    const animate = () => {
      rafId = window.requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);

      // Project midpoint labels cleanly on top of the canvas.
      const curMeasurements = measurementsRef.current;
      if (curMeasurements.length > 0 && container) {
        sceneRoot.updateMatrixWorld(true);
        camera.updateMatrixWorld();
        const cw = container.clientWidth;
        const ch = container.clientHeight;
        for (const item of curMeasurements) {
          const el = labelRefs.current.get(item.id);
          if (!el) continue;
          tmpVec.set(item.midpoint[0], item.midpoint[1], item.midpoint[2]);
          tmpVec.applyMatrix4(sceneRoot.matrixWorld);
          tmpVec.project(camera);
          if (tmpVec.z > 1 || tmpVec.z < -1) {
            el.style.display = "none";
          } else {
            const x = (tmpVec.x * 0.5 + 0.5) * cw;
            const y = (-tmpVec.y * 0.5 + 0.5) * ch;
            el.style.display = "flex";
            el.style.transform = `translate(-50%, -50%) translate(${x.toFixed(1)}px, ${y.toFixed(1)}px)`;
          }
        }
      }
    };
    animate();

    return () => {
      disposed = true;
      window.cancelAnimationFrame(rafId);
      resizeObserver.disconnect();
      renderer.domElement.removeEventListener("pointerdown", onPointerDown);
      renderer.domElement.removeEventListener("pointerup", onPointerUp);
      controls.dispose();
      pointsGeom?.dispose();
      pointsMat?.dispose();
      renderer.dispose();
      if (renderer.domElement.parentElement === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, [pointcloudUrl, camerasUrl]);

  // Sync point size slider.
  useEffect(() => {
    if (pointsMaterialRef.current) {
      pointsMaterialRef.current.size = pointSize;
    }
  }, [pointSize]);

  // Sync camera markers visibility.
  useEffect(() => {
    if (camerasGroupRef.current) {
      camerasGroupRef.current.visible = showCameras;
    }
  }, [showCameras]);

  // Sync grid & axes visibility.
  useEffect(() => {
    if (helpersGroupRef.current) {
      helpersGroupRef.current.visible = showHelpers;
    }
  }, [showHelpers]);

  // Rebuild measurement spheres and lines in the 3D scene when measurements/pending/hover change.
  useEffect(() => {
    const group = measureGroupRef.current;
    if (!group) return;

    while (group.children.length > 0) {
      const child = group.children.pop()!;
      if (child instanceof THREE.Mesh || child instanceof THREE.Line) {
        child.geometry.dispose();
        if (Array.isArray(child.material)) {
          child.material.forEach((m) => m.dispose());
        } else {
          child.material.dispose();
        }
      }
    }

    const sphereR = Math.max(0.008, Math.min(0.045, sceneScaleRef.current * 0.011));

    const addMarker = (pt: Vec3, colorHex: number, scaleMult = 1.0) => {
      const geom = new THREE.SphereGeometry(sphereR * scaleMult, 14, 14);
      const mat = new THREE.MeshBasicMaterial({ color: colorHex });
      const mesh = new THREE.Mesh(geom, mat);
      mesh.position.set(pt[0], pt[1], pt[2]);
      group.add(mesh);
    };

    if (pendingPoint) {
      addMarker(pendingPoint, 0x22d3ee, 1.25);
    }

    for (const item of measurements) {
      const isHovered = hoveredId === item.id;
      const color = flagColorHex(item.flag, isHovered);
      addMarker(item.p1, color, isHovered ? 1.3 : 1.0);
      addMarker(item.p2, color, isHovered ? 1.3 : 1.0);

      const lineGeom = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(item.p1[0], item.p1[1], item.p1[2]),
        new THREE.Vector3(item.p2[0], item.p2[1], item.p2[2]),
      ]);
      const lineMat = new THREE.LineBasicMaterial({ color });
      group.add(new THREE.Line(lineGeom, lineMat));
    }
  }, [measurements, pendingPoint, hoveredId]);

  const setLabelRef = useCallback(
    (id: string) => (el: HTMLDivElement | null) => {
      if (el) {
        labelRefs.current.set(id, el);
      } else {
        labelRefs.current.delete(id);
      }
    },
    [],
  );

  return (
    <div className="viewer-layout">
      <div className="viewer-main">
        <div className="viewer-toolbar">
          <button
            type="button"
            className={`btn ${measureMode ? "btn--primary" : "btn--secondary"}`}
            onClick={toggleMeasureMode}
            aria-pressed={measureMode}
          >
            {measureMode ? "Measure: ON" : "Measure"}
          </button>

          {pendingPoint && (
            <button
              type="button"
              className="btn btn--secondary"
              onClick={cancelPending}
            >
              Cancel pick (Esc)
            </button>
          )}

          <label className="toolbar-toggle">
            <input
              type="checkbox"
              checked={showCameras}
              onChange={(e) => setShowCameras(e.target.checked)}
            />
            <span>Cameras ({cameraCount})</span>
          </label>

          <label className="toolbar-toggle">
            <input
              type="checkbox"
              checked={showHelpers}
              onChange={(e) => setShowHelpers(e.target.checked)}
            />
            <span>Grid &amp; Axes (m)</span>
          </label>

          <label className="toolbar-slider">
            <span>Point size</span>
            <input
              type="range"
              min={pointSizeBounds.min}
              max={pointSizeBounds.max}
              step={pointSizeBounds.step}
              value={pointSize}
              onChange={(e) => setPointSize(parseFloat(e.target.value))}
            />
          </label>

          <button
            type="button"
            className="btn btn--secondary"
            onClick={() => fitViewFnRef.current?.()}
          >
            Reset view
          </button>
        </div>

        {measureMode && (
          <div className="measure-banner" role="status">
            {measuring
              ? "Computing metric distance & local uncertainty..."
              : pendingPoint
                ? "Click the second point to complete measurement (or press Esc to cancel)."
                : "Measure mode active: click a 3D point on the cloud to start."}
          </div>
        )}

        {measureError && <ErrorBanner message={measureError} />}
        {loadError && <ErrorBanner message={loadError} />}

        <div
          ref={mountRef}
          className={`viewer-canvas ${measureMode ? "viewer-canvas--picking" : ""}`}
          data-testid="pointcloud-canvas"
        >
          {loading && (
            <div className="viewer-overlay">
              Loading 3D point cloud ({Math.round(loadProgress * 100)}%)...
            </div>
          )}

          <div className="viewer-labels-layer" aria-hidden="true">
            {measurements.map((item) => (
              <div
                key={item.id}
                ref={setLabelRef(item.id)}
                className={`measure-label ${hoveredId === item.id ? "measure-label--hovered" : ""}`}
              >
                <span>{formatMeasurementLabel(item.distance_m, item.error_m, item.error_pct)}</span>
                <span className={`flag-pill flag-pill--${item.flag.toLowerCase()}`}>
                  {item.flag}
                </span>
              </div>
            ))}
          </div>
        </div>

        <div className="viewer-footer muted">
          <span>{pointCount.toLocaleString()} metric 3D points</span>
          <span>Orbit: left drag &middot; Pan: right drag &middot; Zoom: scroll</span>
        </div>
      </div>

      <MeasurementList
        measurements={measurements}
        hoveredId={hoveredId}
        onHover={setHoveredId}
        onDelete={deleteMeasurement}
      />
    </div>
  );
};
