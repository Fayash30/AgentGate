import { useMemo, useEffect, useRef, useState } from 'react'
import {
  ReactFlow, Background, Controls, Handle, MarkerType,
} from '@xyflow/react'
import {
  Terminal, Workflow, ShieldCheck, Database, FileCheck2, Zap,
  CircleCheck, CircleDashed, Clock3, CircleX, AlertTriangle, ArrowDownRight,
} from 'lucide-react'

const ICONS = { input: Terminal, planner: Workflow, replan: Workflow, gate: ShieldCheck, tool: Database, output: FileCheck2, react: Zap }
const STATUS = {
  completed: { label: 'Completed', tone: 'good', icon: CircleCheck },
  approved: { label: 'Approved', tone: 'good', icon: CircleCheck },
  rejected: { label: 'Rejected', tone: 'bad', icon: CircleX },
  denied: { label: 'Denied', tone: 'bad', icon: CircleX },
  failed: { label: 'Failed', tone: 'bad', icon: AlertTriangle },
  awaiting_approval: { label: 'Awaiting review', tone: 'warn', icon: Clock3 },
  skipped: { label: 'Skipped', tone: 'neutral', icon: ArrowDownRight },
  not_run: { label: 'Not run', tone: 'neutral', icon: CircleDashed },
  planned: { label: 'Planned', tone: 'neutral', icon: CircleDashed },
  proposed: { label: 'Proposed', tone: 'neutral', icon: Clock3 },
  ready: { label: 'Ready', tone: 'neutral', icon: CircleDashed },
  stopped: { label: 'Stopped', tone: 'warn', icon: CircleX },
}
import { layoutTrace } from './trace.js'

export function Status({ state }) {
  const s = STATUS[state] || { label: state || 'Unknown', tone: 'neutral', icon: CircleDashed }
  const Icon = s.icon
  return <span className={`status ${s.tone}`}><Icon size={12} />{s.label}</span>
}

function TraceNode({ data, selected }) {
  const Icon = ICONS[data.kind] || Database
  return <div className={`trace-node node-${data.kind} ${selected ? 'node-selected' : ''} ${data.status === 'awaiting_approval' ? 'node-waiting' : ''}`}>
    <Handle type="target" position={data.targetPosition} className="node-handle" />
    <div className="node-top"><span className="node-icon"><Icon size={19}/></span><span className="node-category">{data.category}</span></div>
    <div className="node-title" title={data.title}>{data.title}</div>
    <Status state={data.status}/>
    <Handle type="source" position={data.sourcePosition} className="node-handle"/>
  </div>
}
const nodeTypes = { trace: TraceNode }

export function WorkflowCanvas({ trace, onSelect, selected, theme, graphKey }) {
  const frameRef = useRef(null)
  const [columns, setColumns] = useState(3)
  useEffect(() => {
    const frame = frameRef.current
    if (!frame) return
    const resize = new ResizeObserver(([entry]) => {
      setColumns(entry.contentRect.width < 540 ? 2 : 3)
    })
    resize.observe(frame)
    return () => resize.disconnect()
  }, [])
  const { nodes, edges } = useMemo(() => {
    const rows = layoutTrace(trace, Math.min(columns, trace.length)).map((layout,i) => ({
      id:layout.id, type:'trace', position:layout.position,
      data:{ ...trace[i], targetPosition:layout.targetPosition, sourcePosition:layout.sourcePosition },
      selected:selected === layout.id, draggable:false,
    }))
    const links = trace.slice(1).map((node,i) => {
      const working = node.status === 'awaiting_approval'
      return {
        id:`${trace[i].id}-${node.id}`,source:trace[i].id,target:node.id,
        type:'smoothstep',animated:working,
        style:{stroke:working?'var(--warning)':'var(--wire)',strokeWidth:1.35,strokeDasharray: ['planned','not_run'].includes(node.status)?'5 5':undefined},
        markerEnd:{type:MarkerType.ArrowClosed,color:working?'#c58c47':'#838984',width:14,height:14},
      }
    })
    return {nodes:rows,edges:links}
  }, [trace,selected,columns])

  return <div className="flow-frame" ref={frameRef}>
    <ReactFlow key={`${graphKey}-${columns}`} nodes={nodes} edges={edges} nodeTypes={nodeTypes}
      forceColorMode={theme} fitView fitViewOptions={{ padding:'18px', minZoom:0.17, maxZoom:1.02 }}
      minZoom={0.15} maxZoom={2} nodesDraggable={false} nodesConnectable={false}
      onNodeClick={(_,node)=>onSelect(node.id)} panOnDrag zoomOnScroll={false} zoomOnPinch
      proOptions={{hideAttribution:false}}>
      <Background color="var(--grid-dot)" gap={22} size={1.1}/>
      <Controls showInteractive={false} position="bottom-right"/>
    </ReactFlow>
  </div>
}
