import { Component, type ErrorInfo, type ReactNode } from 'react';

interface Props {
  children: ReactNode;
  fallbackTitle?: string;
}

interface State {
  hasError: boolean;
  error: Error | null;
}

export class ErrorBoundary extends Component<Props, State> {
  public state: State = {
    hasError: false,
    error: null,
  };

  public static getDerivedStateFromError(error: Error): State {
    return { hasError: true, error };
  }

  public componentDidCatch(error: Error, errorInfo: ErrorInfo) {
    console.error('Uncaught error inside React ErrorBoundary:', error, errorInfo);
  }

  private handleRetry = () => {
    this.setState({ hasError: false, error: null });
  };

  public render() {
    if (this.state.hasError) {
      return (
        <div className="card" style={{ borderLeft: '4px solid #dc2626', marginTop: 16 }}>
          <div className="card-header">
            <div>
              <h3 className="card-title" style={{ color: '#dc2626' }}>
                {this.props.fallbackTitle || 'Đã xảy ra lỗi khi hiển thị trang này'}
              </h3>
              <p className="card-subtitle">
                Hệ thống đã phát hiện lỗi giao diện: {this.state.error?.message || 'Lỗi không xác định'}
              </p>
            </div>
            <button
              type="button"
              className="btn btn-sm btn-primary"
              onClick={this.handleRetry}
            >
              Thử tải lại
            </button>
          </div>
          <div style={{ fontSize: 13, color: '#475569' }}>
            Vui lòng thử bấm nút <strong>"Thử tải lại"</strong> hoặc chuyển sang tab khác rồi quay lại.
          </div>
        </div>
      );
    }

    return this.props.children;
  }
}
