
import React, { useState, useEffect, useCallback, useRef } from 'react';
import { 
  Play, 
  Bot, 
  Loader2, 
  X, 
  Cpu, 
  FolderPlus, 
  FileCode, 
  ChevronRight, 
  Terminal as TerminalIcon,
  Trash2,
  Code2
} from 'lucide-react';
import { PyodideService } from './services/pyodideService';
import { getAIHelp } from './services/geminiService';
import Terminal from './components/Terminal';
import { TerminalLine, FileEntry } from './types';

const INITIAL_CODE = `# Benvenuto nell'IDE Antigravity
# Clicca sull'icona della cartella per caricare un progetto Python

def saluto():
    print("Sistema Antigravity Online.")
    print("Pronto per l'esecuzione di script locali e progetti complessi.")

saluto()
`;

const App: React.FC = () => {
  const [files, setFiles] = useState<FileEntry[]>([
    { path: 'main.py', name: 'main.py', content: INITIAL_CODE, kind: 'file' }
  ]);
  const [activeFilePath, setActiveFilePath] = useState('main.py');
  const [terminalLines, setTerminalLines] = useState<TerminalLine[]>([]);
  const [isInitializing, setIsInitializing] = useState(true);
  const [isRunning, setIsRunning] = useState(false);
  const [isAiLoading, setIsAiLoading] = useState(false);
  const [aiResponse, setAiResponse] = useState<string | null>(null);
  const [showAiPanel, setShowAiPanel] = useState(false);
  
  const pyodideRef = useRef<PyodideService | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const activeFile = files.find(f => f.path === activeFilePath) || files[0];

  const appendToTerminal = useCallback((text: string, type: 'stdout' | 'stderr' | 'system') => {
    setTerminalLines(prev => [...prev, { text, type }]);
  }, []);

  useEffect(() => {
    const init = async () => {
      try {
        const py = new PyodideService((text, type) => {
          appendToTerminal(text, type);
        });
        await py.initialize();
        pyodideRef.current = py;
        setIsInitializing(false);
        appendToTerminal("Runtime Python (WebAssembly) pronto.", "system");
      } catch (err: any) {
        appendToTerminal(`Errore inizializzazione: ${err.message}`, "stderr");
      }
    };
    init();
  }, [appendToTerminal]);

  const handleFolderUpload = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const uploadedFiles = event.target.files;
    if (!uploadedFiles) return;

    const newFiles: FileEntry[] = [];
    const readers: Promise<void>[] = [];

    Array.from(uploadedFiles).forEach((file: any) => {
      // Ignora file non testuali o cartelle nascoste come .git o __pycache__
      if (file.name.startsWith('.') || file.webkitRelativePath.includes('__pycache__')) return;

      const readerPromise = new Promise<void>((resolve) => {
        const reader = new FileReader();
        reader.onload = (e) => {
          newFiles.push({
            path: file.webkitRelativePath || file.name,
            name: file.name,
            content: e.target?.result as string || '',
            kind: 'file'
          });
          resolve();
        };
        reader.readAsText(file);
      });
      readers.push(readerPromise);
    });

    await Promise.all(readers);
    if (newFiles.length > 0) {
      setFiles(newFiles);
      const mainFile = newFiles.find(f => f.name === 'main.py' || f.name.endsWith('.py')) || newFiles[0];
      setActiveFilePath(mainFile.path);
      appendToTerminal(`Progetto caricato: ${newFiles.length} file rilevati.`, 'system');
    }
  };

  const handleRun = async () => {
    if (!pyodideRef.current || isRunning) return;
    
    setIsRunning(true);
    setTerminalLines([]); // Pulisci console all'avvio
    appendToTerminal(`Esecuzione di ${activeFile.name}...`, "system");
    
    try {
      // Sincronizza tutti i file del progetto nel FS virtuale di Python
      await pyodideRef.current.syncFiles(files);
      // Esegue il codice del file attualmente aperto
      await pyodideRef.current.run(activeFile.content);
    } catch (err: any) {
      appendToTerminal(err.message, 'stderr');
    } finally {
      setIsRunning(false);
    }
  };

  const handleAiHelp = async () => {
    setIsAiLoading(true);
    setShowAiPanel(true);
    setAiResponse("Analisi del codice in corso...");
    
    try {
      const lastError = terminalLines.findLast(l => l.type === 'stderr')?.text;
      const response = await getAIHelp(activeFile.content, lastError);
      setAiResponse(response || "Nessun suggerimento disponibile.");
    } catch (err: any) {
      setAiResponse(`Errore AI: ${err.message}`);
    } finally {
      setIsAiLoading(false);
    }
  };

  const handleCodeChange = (newContent: string) => {
    setFiles(prev => prev.map(f => 
      f.path === activeFilePath ? { ...f, content: newContent } : f
    ));
  };

  if (isInitializing) {
    return (
      <div className="flex flex-col items-center justify-center h-screen bg-[#020203] text-white">
        <div className="relative mb-8">
          <div className="w-24 h-24 border-2 border-white/5 rounded-full animate-ping absolute"></div>
          <div className="w-24 h-24 border-2 border-blue-500/30 rounded-full animate-pulse flex items-center justify-center">
            <Cpu className="w-10 h-10 text-blue-400 animate-bounce" />
          </div>
        </div>
        <h1 className="text-xl font-light tracking-[0.3em] uppercase opacity-80">Antigravity</h1>
        <p className="mt-4 text-zinc-500 font-mono text-xs">Caricamento moduli Pyodide...</p>
      </div>
    );
  }

  return (
    <div className="flex flex-col h-screen overflow-hidden text-zinc-300">
      {/* Top Navigation */}
      <header className="h-14 flex items-center justify-between px-6 border-b border-white/5 glass z-20">
        <div className="flex items-center space-x-6">
          <div className="flex items-center space-x-2">
            <div className="w-2 h-2 bg-blue-500 rounded-full animate-pulse shadow-[0_0_8px_rgba(59,130,246,0.5)]"></div>
            <span className="text-xs font-bold tracking-[0.4em] uppercase text-white/90">Antigravity IDE</span>
          </div>
          <div className="h-4 w-[1px] bg-white/10"></div>
          <div className="flex items-center space-x-4">
            <button 
              onClick={() => fileInputRef.current?.click()}
              className="flex items-center space-x-2 text-[11px] uppercase tracking-widest hover:text-white transition-colors opacity-70 hover:opacity-100"
            >
              <FolderPlus className="w-4 h-4" />
              <span>Carica Progetto</span>
            </button>
            <input 
              type="file" 
              ref={fileInputRef} 
              className="hidden" 
              onChange={handleFolderUpload}
              {...({ webkitdirectory: "", directory: "" } as any)}
            />
          </div>
        </div>

        <div className="flex items-center space-x-3">
          <button 
            onClick={handleRun}
            disabled={isRunning}
            className="flex items-center space-x-2 px-5 py-1.5 bg-white text-black rounded-full text-xs font-bold hover:bg-blue-400 transition-all disabled:opacity-30"
          >
            {isRunning ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5 fill-current" />}
            <span>RUN</span>
          </button>
          <button 
            onClick={handleAiHelp}
            className="p-1.5 hover:bg-white/5 rounded-full transition-colors text-zinc-500 hover:text-purple-400"
            title="Assistenza AI"
          >
            <Bot className="w-5 h-5" />
          </button>
        </div>
      </header>

      <main className="flex flex-1 overflow-hidden relative">
        {/* Project Explorer */}
        <aside className="w-64 border-r border-white/5 glass flex flex-col z-10">
          <div className="p-4 flex items-center justify-between text-[10px] uppercase tracking-[0.2em] font-bold text-zinc-500">
            <span>Explorer</span>
            <Code2 className="w-3 h-3" />
          </div>
          <div className="flex-1 overflow-y-auto px-2 py-2 space-y-0.5 custom-scrollbar">
            {files.map((file) => (
              <button
                key={file.path}
                onClick={() => setActiveFilePath(file.path)}
                className={`w-full flex items-center space-x-3 px-3 py-2 rounded-md text-xs transition-all duration-200 group ${
                  activeFilePath === file.path 
                  ? 'bg-white/5 text-white' 
                  : 'text-zinc-500 hover:text-zinc-300 hover:bg-white/[0.02]'
                }`}
              >
                <FileCode className={`w-4 h-4 ${activeFilePath === file.path ? 'text-blue-400' : 'text-zinc-600'}`} />
                <span className="truncate flex-1 text-left">{file.path}</span>
                {activeFilePath === file.path && <div className="w-1 h-1 bg-blue-500 rounded-full"></div>}
              </button>
            ))}
          </div>
        </aside>

        {/* Editor & Terminal */}
        <div className="flex-1 flex flex-col min-w-0 bg-[#020203]">
          {/* Breadcrumbs */}
          <div className="h-8 flex items-center px-6 border-b border-white/5 text-[10px] font-mono text-zinc-600 space-x-2">
            <span>projects</span>
            <ChevronRight className="w-3 h-3" />
            <span className="text-zinc-400">{activeFilePath}</span>
          </div>

          <div className="flex-1 relative overflow-hidden">
            <textarea
              value={activeFile.content}
              onChange={(e) => handleCodeChange(e.target.value)}
              className="absolute inset-0 w-full h-full bg-transparent p-8 outline-none font-mono text-[13px] leading-relaxed resize-none caret-blue-500 text-zinc-300 selection:bg-blue-500/20"
              spellCheck={false}
              placeholder="# Inizia a scrivere il tuo codice..."
            />
          </div>

          <div className="h-1/3 border-t border-white/5">
            <Terminal lines={terminalLines} onClear={() => setTerminalLines([])} />
          </div>
        </div>

        {/* AI Sheet */}
        {showAiPanel && (
          <aside className="absolute right-0 top-0 bottom-0 w-96 glass border-l border-white/10 flex flex-col z-30 animate-in slide-in-from-right duration-500 shadow-2xl">
            <div className="p-5 border-b border-white/5 flex items-center justify-between">
              <div className="flex items-center space-x-3">
                <div className="w-8 h-8 rounded-full bg-purple-500/10 flex items-center justify-center">
                  <Bot className="w-4 h-4 text-purple-400" />
                </div>
                <div>
                  <h2 className="text-xs font-bold uppercase tracking-widest text-white">Gemini Insight</h2>
                  <p className="text-[9px] text-zinc-500 uppercase tracking-tighter">AI Assistant v3</p>
                </div>
              </div>
              <button 
                onClick={() => setShowAiPanel(false)}
                className="text-zinc-500 hover:text-white transition-colors"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            
            <div className="flex-1 overflow-y-auto p-6 space-y-4 font-sans leading-relaxed text-[13px]">
              {isAiLoading ? (
                <div className="flex flex-col items-center justify-center h-full space-y-4 opacity-50">
                  <div className="w-8 h-8 border-2 border-purple-500/20 border-t-purple-500 rounded-full animate-spin"></div>
                  <span className="text-[10px] uppercase tracking-widest font-bold">Elaborazione...</span>
                </div>
              ) : (
                <div className="text-zinc-400 prose prose-invert prose-sm">
                  {aiResponse?.split('\n').map((line, i) => (
                    <p key={i} className="mb-3">{line}</p>
                  ))}
                </div>
              )}
            </div>
          </aside>
        )}
      </main>

      {/* Footer Status Bar */}
      <footer className="h-7 border-t border-white/5 glass flex items-center justify-between px-4 text-[9px] font-bold uppercase tracking-[0.15em] text-zinc-600">
        <div className="flex items-center space-x-6">
          <div className="flex items-center">
            <div className={`w-1.5 h-1.5 rounded-full mr-2 ${isRunning ? 'bg-blue-500 animate-pulse' : 'bg-green-500/50'}`}></div>
            <span>{isRunning ? 'Running' : 'Ready'}</span>
          </div>
          <div className="flex items-center space-x-4">
            <span>Pyodide 0.26.4</span>
            <span className="opacity-50">UTF-8</span>
          </div>
        </div>
        <div className="flex items-center space-x-4">
          <span className="text-blue-500/70">{files.length} Files loaded</span>
          <span className="opacity-50">Wasm-Native</span>
        </div>
      </footer>
    </div>
  );
};

export default App;
