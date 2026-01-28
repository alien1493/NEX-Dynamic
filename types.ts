
export interface FileEntry {
  path: string;
  name: string;
  content: string;
  kind: 'file' | 'directory';
}

export interface TerminalLine {
  text: string;
  type: 'stdout' | 'stderr' | 'system';
}
