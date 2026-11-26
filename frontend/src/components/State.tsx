import { AlertCircle, LoaderCircle, PackageOpen } from 'lucide-react'
export function Loading({ label = 'Loading repository data' }: { label?: string }) { return <div className="state"><LoaderCircle className="spin" size={18}/><span>{label}</span><span className="skeleton" aria-hidden="true"/></div> }
export function ErrorState({ message }: { message: string }) { return <div className="state state-error"><AlertCircle size={18}/><span>{message}</span></div> }
export function Empty({ title, detail }: { title: string; detail: string }) { return <div className="empty"><PackageOpen size={21}/><strong>{title}</strong><span>{detail}</span></div> }
