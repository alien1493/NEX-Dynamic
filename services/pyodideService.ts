
declare var loadPyodide: any;

export class PyodideService {
  private pyodide: any = null;
  private onOutput: (text: string, type: 'stdout' | 'stderr') => void;

  constructor(onOutput: (text: string, type: 'stdout' | 'stderr') => void) {
    this.onOutput = onOutput;
  }

  async initialize() {
    if (this.pyodide) return;

    this.pyodide = await loadPyodide({
      indexURL: "https://cdn.jsdelivr.net/pyodide/v0.26.4/full/",
      stdout: (text: string) => this.onOutput(text, 'stdout'),
      stderr: (text: string) => this.onOutput(text, 'stderr'),
    });

    await this.pyodide.loadPackage(['micropip']);
  }

  // Create directories and write files to Pyodide's virtual FS
  async syncFiles(files: any[]) {
    if (!this.pyodide) return;
    
    for (const file of files) {
      if (file.kind === 'directory') {
        try {
          this.pyodide.FS.mkdirTree(file.path);
        } catch (e) {} // Directory might already exist
      } else {
        // Ensure parent directory exists
        const pathParts = file.path.split('/');
        if (pathParts.length > 1) {
          const dir = pathParts.slice(0, -1).join('/');
          try {
            this.pyodide.FS.mkdirTree(dir);
          } catch (e) {}
        }
        this.pyodide.FS.writeFile(file.path, file.content, { encoding: 'utf8' });
      }
    }
  }

  async run(mainCode: string) {
    if (!this.pyodide) {
      throw new Error("Pyodide non inizializzato");
    }

    try {
      await this.pyodide.runPythonAsync(mainCode);
    } catch (err: any) {
      this.onOutput(err.toString(), 'stderr');
    }
  }
}
