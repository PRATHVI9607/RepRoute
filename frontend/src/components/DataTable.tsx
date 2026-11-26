import type { ReactNode } from 'react'

export interface TableColumn<Row> { key: string; label: string; render?: (row: Row) => ReactNode; align?: 'left' | 'right' | 'center' }
/** Minimal shared table wrapper; data rows always come from an API response. */
export function DataTable<Row extends Record<string, unknown>>({ columns, rows, rowKey, emptyMessage = 'No rows available' }: { columns: TableColumn<Row>[]; rows: Row[]; rowKey: (row: Row, index: number) => string; emptyMessage?: string }) {
  if (!rows.length) return <div className="table-empty">{emptyMessage}</div>
  const numeric = (key: string) => {
    let foundNumber = false
    for (const row of rows) {
      const value = row[key]
      if (typeof value === 'number' && Number.isFinite(value)) foundNumber = true
      else if (value !== null && value !== undefined) return false
    }
    return foundNumber
  }
  const alignment = (column: TableColumn<Row>) => column.align ?? (numeric(column.key) ? 'right' : 'left')
  return <div className="table-wrap"><table><thead><tr>{columns.map(column=><th scope="col" className={`align-${alignment(column)}`} key={column.key}>{column.label}</th>)}</tr></thead><tbody>{rows.map((row,index)=><tr key={rowKey(row,index)}>{columns.map(column=><td className={`align-${alignment(column)}`} key={column.key}>{column.render?column.render(row):String(row[column.key]??'—')}</td>)}</tr>)}</tbody></table></div>
}
