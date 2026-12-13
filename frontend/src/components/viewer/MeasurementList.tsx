import React from "react";
import { formatMeasurementValue, type MeasurementItem } from "./useMeasureTool";

interface MeasurementListProps {
  measurements: MeasurementItem[];
  hoveredId: string | null;
  onHover: (id: string | null) => void;
  onDelete: (id: string) => void;
}

export const MeasurementList: React.FC<MeasurementListProps> = ({
  measurements,
  hoveredId,
  onHover,
  onDelete,
}) => {
  return (
    <aside className="measure-sidebar" aria-label="Measurements">
      <div className="measure-sidebar__head">
        <h3>Measurements ({measurements.length})</h3>
        <span className="muted" style={{ fontSize: "0.78rem" }}>
          Hover to highlight &middot; Esc cancels pick
        </span>
      </div>

      {measurements.length === 0 ? (
        <p className="muted" style={{ marginTop: "12px" }}>
          Turn on <strong>Measure</strong> and click any two points in the 3D cloud to compute
          metric distance and uncertainty.
        </p>
      ) : (
        <ul className="measure-list">
          {measurements.map((item) => {
            const isHovered = hoveredId === item.id;
            return (
              <li
                key={item.id}
                className={`measure-item ${isHovered ? "measure-item--hovered" : ""}`}
                onMouseEnter={() => onHover(item.id)}
                onMouseLeave={() => onHover(null)}
              >
                <div className="measure-item__top">
                  <span className="measure-item__index">#{item.index}</span>
                  <strong className="measure-item__dist">
                    {formatMeasurementValue(item.distance_m, item.error_m, item.error_pct)}
                  </strong>
                  <span className={`flag-pill flag-pill--${item.flag.toLowerCase()}`}>
                    {item.flag}
                  </span>
                </div>

                {item.flag === "Low" && item.warning && (
                  <p className="measure-item__warning" role="note">
                    {item.warning}
                  </p>
                )}

                <div className="measure-item__footer">
                  <span className="measure-item__coords">
                    ({item.p1[0].toFixed(2)}, {item.p1[1].toFixed(2)}, {item.p1[2].toFixed(2)})
                    {" \u2192 "}
                    ({item.p2[0].toFixed(2)}, {item.p2[1].toFixed(2)}, {item.p2[2].toFixed(2)})
                  </span>
                  <button
                    type="button"
                    className="btn-delete"
                    aria-label={`Delete measurement #${item.index}`}
                    onClick={() => onDelete(item.id)}
                  >
                    Delete
                  </button>
                </div>
              </li>
            );
          })}
        </ul>
      )}
    </aside>
  );
};
