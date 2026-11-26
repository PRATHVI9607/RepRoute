import { Component, type ErrorInfo, type ReactNode } from 'react'
export class ErrorBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false }
  static getDerivedStateFromError() { return { failed: true } }
  componentDidCatch(error: Error, info: ErrorInfo) { console.error('RepRoute UI render failed', error, info.componentStack) }
  render() { return this.state.failed ? <main className="page-content"><section className="panel"><div className="state state-error">This page could not be rendered. Reload the application or inspect the browser console.</div></section></main> : this.props.children }
}
