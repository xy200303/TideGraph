'use client'

import { useEffect, useRef, useState } from 'react'
import { Check, Copy } from 'lucide-react'

import { sdkVersions } from '../site'

const ITEMS = [
  { id: 'pip', label: 'Python', cmd: (_v: string) => 'pip install tidegraph' },
  { id: 'cargo', label: 'Rust', cmd: (v: string) => `cargo add --git https://github.com/xy200303/TideGraph --tag v${v} tidegraph` },
  { id: 'go', label: 'Go', cmd: (_v: string) => `go get github.com/xy200303/TideGraph/sdks/go@v${sdkVersions.go}` },
  { id: 'cmake', label: 'C++20', cmd: (_v: string) => 'cmake -S sdks/cpp -B build/cpp && cmake --build build/cpp' },
] as const

export function InstallCommand({ version, en }: { version: string; en: boolean }) {
  const [active, setActive] = useState<(typeof ITEMS)[number]['id']>('pip')
  const [status, setStatus] = useState<'ready' | 'copied' | 'select'>('ready')
  const text = useRef<HTMLElement>(null)

  const current = ITEMS.find(item => item.id === active) ?? ITEMS[0]
  const command = current.cmd(version)
  const label = status === 'copied' ? (en ? 'Copied' : '已复制')
    : status === 'select' ? (en ? 'Select and copy' : '请手动复制')
    : (en ? `Copy ${current.label} install command` : `复制 ${current.label} 安装命令`)

  useEffect(() => {
    if (status === 'ready') return
    const timer = window.setTimeout(() => setStatus('ready'), 2200)
    return () => window.clearTimeout(timer)
  }, [status])

  async function copy() {
    try {
      await navigator.clipboard.writeText(command)
      setStatus('copied')
    } catch {
      if (text.current) window.getSelection()?.selectAllChildren(text.current)
      setStatus('select')
    }
  }

  return (
    <div className="tg-install">
      <div className="tg-install-tabs" role="tablist" aria-label={en ? 'Install language' : '选择安装语言'}>
        {ITEMS.map(item => (
          <button
            key={item.id}
            type="button"
            role="tab"
            aria-selected={active === item.id}
            onClick={() => {
              setActive(item.id)
              setStatus('ready')
            }}
          >
            {item.label}
          </button>
        ))}
      </div>
      <div className="tg-command">
        <span aria-hidden="true">$</span>
        <code ref={text}>{command}</code>
        <button type="button" onClick={copy} title={label} aria-label={label}>
          {status === 'copied' ? <Check size={15} /> : <Copy size={15} />}
        </button>
        <span role="status" className={status === 'ready' ? 'sr-only' : 'tg-feedback'}>
          {status === 'ready' ? '' : label}
        </span>
      </div>
    </div>
  )
}
