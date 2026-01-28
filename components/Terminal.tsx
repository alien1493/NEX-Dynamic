
import React, { useEffect, useRef } from 'react';
import { TerminalLine } from '../types';
import { Terminal as TerminalIcon, Trash2 } from 'lucide-react';

interface TerminalProps {
  lines: TerminalLine[];
  onClear: () => void;
}

const Terminal: React.FC<TerminalProps> = ({ lines, onClear }) => {
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [lines]);

  return (
    <div className="flex flex-col h-full bg-[#050507] border-t border-white/5 font-mono text-[13px] overflow-hidden">
      <div className="flex items-center justify-between px-4 py-2 border-b border-white/5">
        <div className="flex items-center space-x-2 text-zinc-500 uppercase tracking-widest text-[10px] font-semibold">
          <TerminalIcon className="w-3 h-3" />
          <span>Console Output</span>
        </div>
        <button 
          onClick={onClear}
          className="text-zinc-600 hover:text-white transition-colors"
          title="Clear console"
        >
          <Trash2 className="w-3.5 h-3.5" />
        </button>
      </div>
      <div 
        ref={scrollRef}
        className="flex-1 overflow-y-auto p-4 space-y-1.5 custom-scrollbar"
      >
        {lines.map((line, i) => (
          <div 
            key={i} 
            className={`
              whitespace-pre-wrap break-all leading-relaxed
              ${line.type === 'stderr' ? 'text-red-400/90' : ''}
              ${line.type === 'system' ? 'text-blue-400/80 font-medium' : ''}
              ${line.type === 'stdout' ? 'text-zinc-300' : ''}
            `}
          >
            {line.type === 'system' && <span className="mr-2 opacity-50">❯</span>}
            {line.text}
          </div>
        ))}
        {lines.length === 0 && (
          <div className="text-zinc-700 italic font-sans">Nessun output registrato. Esegui il codice per vedere i risultati.</div>
        )}
      </div>
    </div>
  );
};

export default Terminal;
