import type { ChatSourceHit, GraphData, SourceItem } from '../types/synapsia';

const API_BASE = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000';

export async function fetchGraph(threshold: number, maxLinks = 4): Promise<GraphData> {
    const res = await fetch(`${API_BASE}/graph?threshold=${threshold}&max_links=${maxLinks}`);
    if (!res.ok) throw new Error('Impossible de charger le graphe 3D');
    return res.json();
}

export async function fetchSources(): Promise<SourceItem[]> {
    const res = await fetch(`${API_BASE}/sources`);
    if (!res.ok) throw new Error('Impossible de charger les sources');
    const data = await res.json();
    return data.sources;
}

export async function uploadFiles(files: FileList | File[]) {
    const formData = new FormData();
    Array.from(files).forEach((file) => formData.append('files', file));

    const res = await fetch(`${API_BASE}/upload`, {
        method: 'POST',
        body: formData,
    });
    if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err?.detail?.errors?.[0]?.error || 'Échec de l’import');
    }
    return res.json();
}

export async function deleteSource(sourceName: string): Promise<void> {
    const res = await fetch(`${API_BASE}/sources/${encodeURIComponent(sourceName)}`, {
        method: 'DELETE',
    });
    if (!res.ok) throw new Error('Impossible de supprimer cette source');
}

export async function streamChat(
    question: string,
    callbacks: {
        onSources: (hits: ChatSourceHit[]) => void;
        onToken: (token: string) => void;
        onError: (message: string) => void;
        onDone: () => void;
    },
    topK = 5
): Promise<void> {
    const res = await fetch(`${API_BASE}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question, top_k: topK }),
    });

    if (!res.ok || !res.body) {
        callbacks.onError('Erreur de connexion avec le serveur RAG.');
        callbacks.onDone();
        return;
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop() ?? '';

        for (const line of lines) {
            if (!line.startsWith('data: ')) continue;
            const payload = JSON.parse(line.slice(6));
            if (payload.type === 'sources') callbacks.onSources(payload.sources);
            else if (payload.type === 'token') callbacks.onToken(payload.content);
            else if (payload.type === 'error') callbacks.onError(payload.message);
            else if (payload.type === 'done') callbacks.onDone();
        }
    }
}