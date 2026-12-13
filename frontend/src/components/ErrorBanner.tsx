import React from "react";

interface ErrorBannerProps {
  message: string;
  actionLabel?: string;
  onAction?: () => void;
}

export const ErrorBanner: React.FC<ErrorBannerProps> = ({
  message,
  actionLabel,
  onAction,
}) => {
  return (
    <div className="error-banner" role="alert">
      <div className="error-banner__content">
        <strong className="error-banner__title">Something went wrong</strong>
        <p className="error-banner__message">{message}</p>
      </div>
      {actionLabel && onAction && (
        <button
          type="button"
          className="btn btn--secondary"
          onClick={onAction}
        >
          {actionLabel}
        </button>
      )}
    </div>
  );
};
