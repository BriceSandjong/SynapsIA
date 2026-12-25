import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import ForceGraph3D, { type ForceGraphMethods } from 'react-force-graph-3d';
import * as THREE from 'three';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import {
  FileText,
  PanelRightClose,
  PanelRightOpen,
  Pause,
  Play,
  Plus,
  RotateCcw,
  Send,
  Sparkles,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import {
  deleteSource,
  fetchGraph,
  fetchSources,
  streamChat,
  uploadFiles,
} from './services/api';
import type {
  ChatMessage,
  GraphData,
  GraphLink,
  GraphNode,
  SourceItem,
} from './types/synapsia';

interface Conversation {
  id: string;
  title: string;
  messages: ChatMessage[];
  isStreaming: boolean;
  highlightedIds: string[];
}

const STORAGE_KEY = 'synapsia_conversations_v1';

const WELCOME_MESSAGE: ChatMessage = {
  role: 'assistant',
  content:
      "Bonjour ! Je suis **SynapsIA**, ton second cerveau interactif. Pose-moi une question sur tes documents ou sur n'importe quel sujet : je te réponds clairement et j'illumine les neurones associés.",
};

function createConversation(index = 1): Conversation {
  return {
    id: crypto.randomUUID(),
    title: `Conv ${index}`,
    messages: [{ ...WELCOME_MESSAGE }],
    isStreaming: false,
    highlightedIds: [],
  };
}

function loadInitialConversations(): Conversation[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as Conversation[];
      if (Array.isArray(parsed) && parsed.length > 0) {
        return parsed.map((c) => ({ ...c, isStreaming: false }));
      }
    }
  } catch {
    // ignore storage errors
  }
  return [createConversation(1)];
}

/** PRNG déterministe (Mulberry32) */
function seededRandom(seedStr: string): () => number {
  let h = 1779033703 ^ seedStr.length;
  for (let i = 0; i < seedStr.length; i++) {
    h = Math.imul(h ^ seedStr.charCodeAt(i), 3432918353);
    h = (h << 13) | (h >>> 19);
  }
  return () => {
    h = Math.imul(h ^ (h >>> 16), 2246822507);
    h = Math.imul(h ^ (h >>> 13), 3266489909);
    h ^= h >>> 16;
    return (h >>> 0) / 4294967296;
  };
}

function sampleBrainPoint(
    rand: () => number,
    hemisphere: number,
    shellBias: number
): { x: number; y: number; z: number } {
  const isCerebellum = rand() < 0.085;
  if (isCerebellum) {
    const u = rand() * 2 - 1;
    const theta = rand() * Math.PI * 2;
    const sinPhi = Math.sqrt(Math.max(0, 1 - u * u));
    const r = 0.65 + rand() * 0.35;
    return {
      x: hemisphere * (10 + Math.abs(sinPhi * Math.cos(theta)) * 24 * r),
      y: -38 + u * 16 * r,
      z: -48 + sinPhi * Math.sin(theta) * 20 * r,
    };
  }

  const u = rand() * 2 - 1;
  const theta = rand() * Math.PI * 2;
  const sinPhi = Math.sqrt(Math.max(0, 1 - u * u));
  const r = shellBias + (1 - shellBias) * Math.pow(rand(), 0.45);

  const sx = sinPhi * Math.cos(theta) * r;
  const sy = u * r;
  const sz = sinPhi * Math.sin(theta) * r;

  const folds =
      1 +
      0.055 * Math.sin(sx * 9.5 + sz * 7.5) * Math.cos(sy * 8.5) +
      0.025 * Math.cos(sz * 13 - sy * 6);

  const taper = 1 - 0.14 * Math.pow(Math.abs(sz), 1.6);
  const fissure = 6 + (sy > 0.2 ? 3 : 0);
  const x = hemisphere * (fissure + Math.abs(sx) * 56 * taper) * folds;

  let y = (sy >= 0 ? sy * 54 : sy * 30) * folds;
  if (sy < -0.05 && sz > -0.25 && sz < 0.55) {
    y -= 9 * Math.abs(sx);
  }
  const z = sz * 88 * folds;
  return { x, y, z };
}

function applyBrainLayout(nodes: GraphNode[]): GraphNode[] {
  return nodes.map((node, idx) => {
    const rand = seededRandom(node.id);
    const hemisphere = idx % 2 === 0 ? -1 : 1;
    const p = sampleBrainPoint(rand, hemisphere, 0.72);
    return { ...node, x: p.x, y: p.y, z: p.z, fx: p.x, fy: p.y, fz: p.z } as GraphNode;
  });
}

function createGhostCortex(): THREE.Points {
  const count = 1900;
  const positions = new Float32Array(count * 3);
  const colors = new Float32Array(count * 3);
  const rand = seededRandom('synapsia-cortex-shell-v2');

  const cCyan = new THREE.Color('#38bdf8');
  const cIndigo = new THREE.Color('#6366f1');
  const temp = new THREE.Color();

  for (let i = 0; i < count; i++) {
    const hemisphere = i % 2 === 0 ? -1 : 1;
    const p = sampleBrainPoint(rand, hemisphere, 0.92);
    positions[i * 3] = p.x;
    positions[i * 3 + 1] = p.y;
    positions[i * 3 + 2] = p.z;

    const mix = Math.min(1, Math.max(0, (p.z + 85) / 170));
    temp.copy(cIndigo).lerp(cCyan, mix);
    colors[i * 3] = temp.r;
    colors[i * 3 + 1] = temp.g;
    colors[i * 3 + 2] = temp.b;
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));

  const mat = new THREE.PointsMaterial({
    size: 0.95,
    vertexColors: true,
    transparent: true,
    opacity: 0.24,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });

  const points = new THREE.Points(geo, mat);
  points.name = 'synapsia-cortex-shell';
  return points;
}

// Géométries partagées (évite les fuites mémoire WebGL et l'écran noir)
const SHARED_CORE_GEO = new THREE.SphereGeometry(1, 10, 10);
const SHARED_HALO_GEO = new THREE.SphereGeometry(2.8, 12, 12);
const SHARED_HALO_MAT = new THREE.MeshBasicMaterial({
  color: '#38bdf8',
  transparent: true,
  opacity: 0.42,
  blending: THREE.AdditiveBlending,
  depthWrite: false,
});

export function App() {
  const fgRef = useRef<ForceGraphMethods<GraphNode, GraphLink> | undefined>(undefined);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const messagesEndRef = useRef<HTMLDivElement | null>(null);
  const angleRef = useRef(0.55);

  const [canvasSize, setCanvasSize] = useState({
    width: window.innerWidth,
    height: window.innerHeight,
  });

  const [rawGraph, setRawGraph] = useState<GraphData>({ nodes: [], links: [] });
  const [sources, setSources] = useState<SourceItem[]>([]);
  const [threshold, setThreshold] = useState(0.45);
  const [selectedNode, setSelectedNode] = useState<GraphNode | null>(null);
  const [activeTab, setActiveTab] = useState<'chat' | 'note'>('chat');

  const [drawerOpen, setDrawerOpen] = useState(true);
  const [autoRotate, setAutoRotate] = useState(true);
  const [camPreset, setCamPreset] = useState<'3d' | 'top' | 'side'>('3d');

  // --- Gestion de plusieurs conversations en parallèle ---
  const [conversations, setConversations] = useState<Conversation[]>(loadInitialConversations);
  const [activeConvId, setActiveConvId] = useState<string>(() => loadInitialConversations()[0].id);
  const [question, setQuestion] = useState('');

  const [isDragging, setIsDragging] = useState(false);
  const [status, setStatus] = useState('');
  const [error, setError] = useState('');

  const activeConv = useMemo(
      () => conversations.find((c) => c.id === activeConvId) ?? conversations[0],
      [conversations, activeConvId]
  );

  const highlightedIds = useMemo(
      () => new Set(activeConv?.highlightedIds ?? []),
      [activeConv?.highlightedIds]
  );

  // Sauvegarde automatique des conversations dans localStorage
  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(conversations));
    } catch {
      // ignore quota errors
    }
  }, [conversations]);

  // Suivi propre de la taille du canvas (évite un rendu noir après resize/refresh)
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      const rect = entries[0]?.contentRect;
      if (rect && rect.width > 0 && rect.height > 0) {
        setCanvasSize({ width: rect.width, height: rect.height });
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const graphData = useMemo<GraphData>(
      () => ({
        nodes: applyBrainLayout(rawGraph.nodes),
        links: rawGraph.links,
      }),
      [rawGraph]
  );

  const loadData = useCallback(async (simThreshold: number) => {
    try {
      const [graph, srcs] = await Promise.all([
        fetchGraph(simThreshold),
        fetchSources(),
      ]);
      setRawGraph(graph);
      setSources(srcs);
      setError('');
    } catch (err) {
      setError(
          err instanceof Error
              ? err.message
              : 'Backend FastAPI inaccessible (lance python -m uvicorn app.main:app --reload).'
      );
    }
  }, []);

  useEffect(() => {
    loadData(threshold);
  }, [threshold, loadData]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [activeConv?.messages, activeConvId]);

  // Ajout unique du cortex fantôme + position caméra initiale
  useEffect(() => {
    const fg = fgRef.current;
    if (!fg) return;
    const scene = fg.scene();
    if (!scene.getObjectByName('synapsia-cortex-shell')) {
      scene.add(createGhostCortex());
    }
    fg.cameraPosition({ x: 185, y: 48, z: 185 }, { x: 0, y: 0, z: 0 }, 0);
  }, []);

  // Rotation orbitale lente
  useEffect(() => {
    if (!autoRotate) return;
    let rafId = 0;
    const distance = 250;

    const tick = () => {
      const fg = fgRef.current;
      if (fg) {
        angleRef.current += 0.0016;
        fg.cameraPosition({
          x: Math.sin(angleRef.current) * distance,
          y: camPreset === 'top' ? 210 : 38,
          z: Math.cos(angleRef.current) * distance,
        });
      }
      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [autoRotate, camPreset]);

  const setView = useCallback(
      (preset: '3d' | 'top' | 'side') => {
        setCamPreset(preset);
        setAutoRotate(false);
        setConversations((prev) =>
            prev.map((c) => (c.id === activeConvId ? { ...c, highlightedIds: [] } : c))
        );
        const fg = fgRef.current;
        if (!fg) return;
        if (preset === 'top') {
          fg.cameraPosition({ x: 0, y: 260, z: 1 }, { x: 0, y: 0, z: 0 }, 900);
        } else if (preset === 'side') {
          fg.cameraPosition({ x: 260, y: 8, z: 0 }, { x: 0, y: 0, z: 0 }, 900);
        } else {
          angleRef.current = 0.55;
          fg.cameraPosition({ x: 185, y: 48, z: 185 }, { x: 0, y: 0, z: 0 }, 900);
        }
      },
      [activeConvId]
  );

  const focusNode = useCallback((node: GraphNode) => {
    if (!fgRef.current || node.x === undefined || node.y === undefined || node.z === undefined) {
      return;
    }
    setAutoRotate(false);
    const distance = 125;
    const mag = Math.hypot(node.x, node.y, node.z) || 1;
    const ratio = 1 + distance / mag;
    fgRef.current.cameraPosition(
        { x: node.x * ratio, y: node.y * ratio, z: node.z * ratio },
        { x: node.x, y: node.y, z: node.z },
        1000
    );
  }, []);

  const handleNodeClick = useCallback(
      (node: GraphNode) => {
        setSelectedNode(node);
        setActiveTab('note');
        setDrawerOpen(true);
        focusNode(node);
      },
      [focusNode]
  );

  const handleFiles = async (files: FileList | File[]) => {
    if (!files.length) return;
    setStatus('Indexation neuronale...');
    setError('');
    try {
      const res = await uploadFiles(files);
      const count = res.indexed.reduce(
          (acc: number, item: { chunks_indexed: number }) => acc + item.chunks_indexed,
          0
      );
      setStatus(`${res.indexed.length} fichier(s) · ${count} neurones ajoutés`);
      await loadData(threshold);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Erreur lors de l’import');
      setStatus('');
    }
  };

  const handleDeleteSource = async (sourceName: string) => {
    try {
      await deleteSource(sourceName);
      if (selectedNode?.source === sourceName) setSelectedNode(null);
      setStatus(`${sourceName} supprimé.`);
      await loadData(threshold);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Erreur de suppression');
    }
  };

  const handleNewConversation = () => {
    const newConv = createConversation(conversations.length + 1);
    setConversations((prev) => [...prev, newConv]);
    setActiveConvId(newConv.id);
    setActiveTab('chat');
  };

  const handleDeleteConversation = (id: string, e: React.MouseEvent) => {
    e.stopPropagation();
    setConversations((prev) => {
      const filtered = prev.filter((c) => c.id !== id);
      if (filtered.length === 0) {
        const fresh = createConversation(1);
        setActiveConvId(fresh.id);
        return [fresh];
      }
      if (activeConvId === id) {
        setActiveConvId(filtered[filtered.length - 1].id);
      }
      return filtered;
    });
  };

  const handleAsk = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = question.trim();
    const targetConvId = activeConv.id;
    if (!trimmed || activeConv.isStreaming) return;

    setQuestion('');
    setActiveTab('chat');
    setError('');

    // Ajoute le message utilisateur et la bulle assistant vide dans la bonne conversation
    setConversations((prev) =>
        prev.map((c) => {
          if (c.id !== targetConvId) return c;
          const isFirstQuestion = c.messages.every((m) => m.role !== 'user');
          const nextTitle = isFirstQuestion
              ? trimmed.slice(0, 20) + (trimmed.length > 20 ? '…' : '')
              : c.title;
          return {
            ...c,
            title: nextTitle,
            isStreaming: true,
            messages: [
              ...c.messages,
              { role: 'user', content: trimmed },
              { role: 'assistant', content: '' },
            ],
          };
        })
    );

    await streamChat(trimmed, {
      onSources: (hits) => {
        const ids = hits.map((h) => h.id);
        setConversations((prev) =>
            prev.map((c) => (c.id === targetConvId ? { ...c, highlightedIds: ids } : c))
        );
        if (targetConvId === activeConvId) {
          const target = graphData.nodes.find((n) => n.id === hits[0]?.id);
          if (target) focusNode(target);
        }
      },
      onToken: (token) => {
        setConversations((prev) =>
            prev.map((c) => {
              if (c.id !== targetConvId) return c;
              return {
                ...c,
                messages: c.messages.map((msg, idx) =>
                    idx === c.messages.length - 1 && msg.role === 'assistant'
                        ? { ...msg, content: msg.content + token }
                        : msg
                ),
              };
            })
        );
      },
      onError: (msg) => setError(msg),
      onDone: () => {
        setConversations((prev) =>
            prev.map((c) => (c.id === targetConvId ? { ...c, isStreaming: false } : c))
        );
      },
    });
  };

  // Rendu 3D optimisé réutilisant la même géométrie (zéro fuite mémoire)
  const renderNeuron = useCallback(
      (nodeObj: object) => {
        const node = nodeObj as GraphNode;
        const isActive = highlightedIds.has(node.id);
        const dimmed = highlightedIds.size > 0 && !isActive;

        const group = new THREE.Group();
        const coreColor = isActive ? '#ffffff' : dimmed ? '#1e293b' : node.color;
        const scale = isActive ? 2.2 : 0.92;

        const coreMat = new THREE.MeshBasicMaterial({
          color: coreColor,
          transparent: true,
          opacity: dimmed ? 0.16 : isActive ? 1 : 0.92,
        });
        const coreMesh = new THREE.Mesh(SHARED_CORE_GEO, coreMat);
        coreMesh.scale.setScalar(scale);
        group.add(coreMesh);

        if (isActive) {
          const haloMesh = new THREE.Mesh(SHARED_HALO_GEO, SHARED_HALO_MAT);
          haloMesh.scale.setScalar(scale);
          group.add(haloMesh);
        }

        return group;
      },
      [highlightedIds]
  );

  // Fonctions de liens stabilisées
  const getLinkColor = useCallback(
      (link: object) => {
        const l = link as GraphLink;
        const srcId = typeof l.source === 'object' ? (l.source as GraphNode).id : l.source;
        const tgtId = typeof l.target === 'object' ? (l.target as GraphNode).id : l.target;
        if (highlightedIds.size > 0) {
          return highlightedIds.has(srcId) || highlightedIds.has(tgtId)
              ? 'rgba(125, 211, 252, 0.92)'
              : 'rgba(56, 189, 248, 0.08)';
        }
        return 'rgba(56, 189, 248, 0.34)';
      },
      [highlightedIds]
  );

  const getLinkWidth = useCallback(
      (link: object) => {
        const l = link as GraphLink;
        const srcId = typeof l.source === 'object' ? (l.source as GraphNode).id : l.source;
        const tgtId = typeof l.target === 'object' ? (l.target as GraphNode).id : l.target;
        return highlightedIds.has(srcId) || highlightedIds.has(tgtId) ? 1.5 : 0.4;
      },
      [highlightedIds]
  );

  const getParticleCount = useCallback(
      (link: object) => {
        const l = link as GraphLink;
        const srcId = typeof l.source === 'object' ? (l.source as GraphNode).id : l.source;
        const tgtId = typeof l.target === 'object' ? (l.target as GraphNode).id : l.target;
        if (highlightedIds.size > 0) {
          return highlightedIds.has(srcId) || highlightedIds.has(tgtId) ? 5 : 0;
        }
        return 2;
      },
      [highlightedIds]
  );

  return (
      <div className="app-shell">
        <div
            ref={containerRef}
            className="graph-container"
            onPointerDown={() => autoRotate && setAutoRotate(false)}
        >
          <ForceGraph3D
              ref={fgRef}
              width={canvasSize.width}
              height={canvasSize.height}
              graphData={graphData}
              backgroundColor="rgba(0,0,0,0)"
              cooldownTicks={0}
              showNavInfo={false}
              nodeThreeObject={renderNeuron}
              nodeLabel={(node) => {
                const n = node as GraphNode;
                return `${n.label}\n${n.preview}`;
              }}
              linkColor={getLinkColor}
              linkWidth={getLinkWidth}
              linkOpacity={0.8}
              linkDirectionalParticles={getParticleCount}
              linkDirectionalParticleSpeed={0.006}
              linkDirectionalParticleWidth={1.6}
              linkDirectionalParticleColor={() => '#7dd3fc'}
              onNodeClick={(node) => handleNodeClick(node as GraphNode)}
              onBackgroundClick={() =>
                  setConversations((prev) =>
                      prev.map((c) => (c.id === activeConvId ? { ...c, highlightedIds: [] } : c))
                  )
              }
          />
        </div>

        {/* Badge marque minimaliste */}
        <div className="hud-top-left">
          <div className="brand-pill">
            <span className="brand-dot" />
            <span className="brand-name">SynapsIA</span>
            <span className="brand-stats">
            {graphData.nodes.length} neurones · {graphData.links.length} synapses
          </span>
          </div>
        </div>

        {graphData.nodes.length === 0 && (
            <div className="empty-hint">
              Cortex prêt — importe des documents pour activer tes neurones.
            </div>
        )}

        {/* Barre caméra */}
        <div className="camera-bar">
          <button
              className={`cam-btn ${camPreset === '3d' && !autoRotate ? 'active' : ''}`}
              onClick={() => setView('3d')}
          >
            3D
          </button>
          <button
              className={`cam-btn ${camPreset === 'top' ? 'active' : ''}`}
              onClick={() => setView('top')}
          >
            Dessus
          </button>
          <button
              className={`cam-btn ${camPreset === 'side' ? 'active' : ''}`}
              onClick={() => setView('side')}
          >
            Profil
          </button>
          <button
              className={`cam-btn ${autoRotate ? 'active' : ''}`}
              onClick={() => setAutoRotate((v) => !v)}
              title={autoRotate ? 'Mettre en pause' : 'Rotation douce'}
          >
            {autoRotate ? <Pause size={13} /> : <Play size={13} />}
          </button>
          <button
              className="cam-btn"
              onClick={() => {
                setView('3d');
                setAutoRotate(true);
              }}
              title="Recentrer"
          >
            <RotateCcw size={13} />
          </button>
        </div>

        <button
            className="drawer-toggle"
            onClick={() => setDrawerOpen((v) => !v)}
            title={drawerOpen ? 'Masquer le panneau' : 'Ouvrir le panneau'}
        >
          {drawerOpen ? <PanelRightClose size={17} /> : <PanelRightOpen size={17} />}
        </button>

        {/* Panneau latéral */}
        <aside className={`sidebar ${drawerOpen ? '' : 'closed'}`}>
          <div className="sidebar-header">
            <span className="sidebar-title">Base de connaissances</span>
          </div>

          <div className="section-card">
            <div
                className={`upload-zone ${isDragging ? 'dragging' : ''}`}
                onClick={() => fileInputRef.current?.click()}
                onDragOver={(e) => {
                  e.preventDefault();
                  setIsDragging(true);
                }}
                onDragLeave={() => setIsDragging(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setIsDragging(false);
                  handleFiles(e.dataTransfer.files);
                }}
            >
              <Upload size={15} />
              <span>Importer PDF, PPTX, DOCX, MD, TXT ou image</span>
            </div>
            <input
                ref={fileInputRef}
                type="file"
                multiple
                hidden
                accept=".pdf,.pptx,.docx,.md,.txt,.png,.jpg,.jpeg,.webp"
                onChange={(e) => e.target.files && handleFiles(e.target.files)}
            />

            {status && <div className="status-line">{status}</div>}
            {error && <div className="error-line">{error}</div>}

            <div className="slider-row">
              <div className="slider-header">
                <span>Densité synaptique (seuil)</span>
                <strong>{threshold.toFixed(2)}</strong>
              </div>
              <input
                  type="range"
                  min="0.1"
                  max="0.95"
                  step="0.05"
                  value={threshold}
                  onChange={(e) => setThreshold(parseFloat(e.target.value))}
              />
            </div>

            {sources.length > 0 && (
                <div className="sources-list">
                  {sources.map((s) => (
                      <div key={s.source} className="source-item">
                        <div className="source-name" title={s.source}>
                          <FileText size={11} style={{ marginRight: 6, verticalAlign: 'middle' }} />
                          {s.source}
                          <span className="source-meta">{s.chunks}</span>
                        </div>
                        <button
                            className="icon-btn"
                            title="Supprimer"
                            onClick={() => handleDeleteSource(s.source)}
                        >
                          <Trash2 size={12} />
                        </button>
                      </div>
                  ))}
                </div>
            )}
          </div>

          <div className="tabs">
            <button
                className={`tab-btn ${activeTab === 'chat' ? 'active' : ''}`}
                onClick={() => setActiveTab('chat')}
            >
              <Sparkles size={13} />
              Chat
            </button>
            <button
                className={`tab-btn ${activeTab === 'note' ? 'active' : ''}`}
                onClick={() => setActiveTab('note')}
            >
              <FileText size={13} />
              Neurone
            </button>
          </div>

          {activeTab === 'chat' ? (
              <div className="section-card chat-box">
                {/* Onglets de conversations en parallèle */}
                <div className="conv-bar">
                  {conversations.map((c) => (
                      <button
                          key={c.id}
                          className={`conv-pill ${c.id === activeConv.id ? 'active' : ''}`}
                          onClick={() => setActiveConvId(c.id)}
                          title={c.title}
                      >
                        {c.isStreaming && <span className="conv-dot" />}
                        <span className="conv-title">{c.title}</span>
                        {conversations.length > 1 && (
                            <X
                                size={11}
                                className="conv-close"
                                onClick={(e) => handleDeleteConversation(c.id, e)}
                            />
                        )}
                      </button>
                  ))}
                  <button
                      className="conv-add"
                      onClick={handleNewConversation}
                      title="Nouvelle conversation en parallèle"
                  >
                    <Plus size={13} />
                  </button>
                </div>

                <div className="messages">
                  {activeConv.messages.map((m, i) => (
                      <div key={i} className={`msg ${m.role}`}>
                        {m.role === 'assistant' ? (
                            <div className="markdown-body">
                              <ReactMarkdown remarkPlugins={[remarkGfm]}>
                                {m.content || (activeConv.isStreaming && i === activeConv.messages.length - 1 ? '...' : '')}
                              </ReactMarkdown>
                            </div>
                        ) : (
                            m.content
                        )}
                      </div>
                  ))}
                  <div ref={messagesEndRef} />
                </div>

                <form className="chat-form" onSubmit={handleAsk}>
                  <input
                      type="text"
                      placeholder="Interroge ton cerveau..."
                      value={question}
                      onChange={(e) => setQuestion(e.target.value)}
                      disabled={activeConv.isStreaming}
                  />
                  <button className="send-btn" type="submit" disabled={activeConv.isStreaming}>
                    <Send size={14} />
                  </button>
                </form>
              </div>
          ) : (
              <div className="section-card note-detail">
                {selectedNode ? (
                    <>
                      <strong style={{ color: '#f8fafc', display: 'block', marginBottom: 8 }}>
                        {selectedNode.label}
                      </strong>
                      {selectedNode.text}
                    </>
                ) : (
                    <span style={{ color: '#64748b' }}>
                Clique sur un neurone du cerveau pour afficher son contenu.
              </span>
                )}
              </div>
          )}
        </aside>
      </div>
  );
}

export default App;