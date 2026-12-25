export interface GraphNode {
    id: string;
    label: string;
    source: string;
    file_type: string;
    chunk_index: number;
    preview: string;
    text: string;
    color: string;
    val: number;
    x?: number;
    y?: number;
    z?: number;
}

export interface GraphLink {
    source: string | GraphNode;
    target: string | GraphNode;
    weight: number;
}

export interface GraphData {
    nodes: GraphNode[];
    links: GraphLink[];
}

export interface SourceItem {
    source: string;
    file_type: string;
    chunks: number;
}

export interface ChatSourceHit {
    id: string;
    text: string;
    source: string;
    file_type: string;
    chunk_index: number;
    score: number;
}

export interface ChatMessage {
    role: 'user' | 'assistant';
    content: string;
    sources?: ChatSourceHit[];
}