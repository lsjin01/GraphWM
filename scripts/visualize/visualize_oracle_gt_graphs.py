#!/usr/bin/env python3
"""Render aligned RGB, task graph, scene graph, and grounding from oracle GT."""
from __future__ import annotations

import argparse
import gzip
import json
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

CAMERAS = (
    "robot0_agentview_left",
    "robot0_agentview_right",
    "robot0_eye_in_hand",
)
STATE_COLORS = {
    "pending": (155, 155, 155),
    "active": (0, 150, 255),
    "completed": (45, 180, 45),
}


def args_parser():
    p=argparse.ArgumentParser()
    p.add_argument('--task',required=True)
    p.add_argument('--episode',type=int,default=0)
    p.add_argument('--graph-root',type=Path,default=Path('outputs/graph_gt'))
    p.add_argument('--decoded-root',type=Path,default=Path('/dataset/robocasa365/decoded_cache'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--fps',type=int,default=20)
    return p.parse_args()


def short(value: str) -> str:
    return value.rsplit('/',1)[-1]


def put(canvas, text, xy, scale=.42, color=(25,25,25), thickness=1):
    cv2.putText(canvas,text,xy,cv2.FONT_HERSHEY_SIMPLEX,scale,color,thickness,cv2.LINE_AA)


def positions(nodes, x0, x1, y0, y1):
    levels={}
    for node in nodes: levels.setdefault(int(node.get('level',0)),[]).append(node['id'])
    result={}
    ys=np.linspace(y0,y1,max(1,len(levels)))
    for y,level in zip(ys,sorted(levels)):
        ids=levels[level]; xs=np.linspace(x0,x1,len(ids)+2)[1:-1]
        for x,node_id in zip(xs,ids): result[node_id]=(int(x),int(y))
    return result


def scene_positions(nodes, cx=1190, cy=535, rx=290, ry=185):
    result={}
    for i,node in enumerate(nodes):
        angle=-np.pi/2+2*np.pi*i/max(1,len(nodes))
        result[node['id']]=(int(cx+rx*np.cos(angle)),int(cy+ry*np.sin(angle)))
    return result


def edge(canvas,a,b,label,color,thickness=1):
    cv2.line(canvas,a,b,color,thickness,cv2.LINE_AA)
    mid=((a[0]+b[0])//2,(a[1]+b[1])//2)
    put(canvas,label,(mid[0]+2,mid[1]-3),.30,color,1)


def main():
    args=args_parser(); stem=f'episode_{args.episode:06d}'
    graph_path=args.graph_root/args.task/f'{stem}.graph_gt.json.gz'
    with gzip.open(graph_path,'rt') as f: doc=json.load(f)
    arrays=[]
    for camera in CAMERAS:
        matches=list((args.decoded_root/args.task).rglob(f'observation.images.{camera}/{stem}.npy'))
        if len(matches)!=1: raise RuntimeError(f'{camera}: expected one cache, got {matches}')
        arrays.append(np.load(matches[0],mmap_mode='r'))
    frames=doc['frames']; lengths=[len(frames),*[len(a) for a in arrays]]
    if len(set(lengths))!=1: raise RuntimeError(f'frame alignment mismatch: {lengths}')
    task_nodes=doc['task_graph']['nodes']; scene_nodes=doc['scene_graph']['nodes']
    task_pos=positions(task_nodes,85,650,350,710); scene_pos=scene_positions(scene_nodes)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    raw=args.output.with_name(args.output.stem+'_mp4v.mp4')
    writer=cv2.VideoWriter(str(raw),cv2.VideoWriter_fourcc(*'mp4v'),args.fps,(1536,768))
    if not writer.isOpened(): raise RuntimeError(f'cannot open {raw}')
    transitions=[]; previous_active=object()
    for index,frame in enumerate(frames):
        canvas=np.full((768,1536,3),245,np.uint8)
        for camera,image,x in zip(CAMERAS,arrays,(0,256,512)):
            rgb=np.asarray(image[index]); canvas[0:256,x:x+256]=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
            put(canvas,camera.replace('robot0_',''),(x+7,22),.42,(255,255,255),1)
        cv2.rectangle(canvas,(768,0),(1535,255),(232,238,243),-1)
        active=frame.get('active_task')
        if active!=previous_active:
            transitions.append({'frame':index,'active_task':active}); previous_active=active
        put(canvas,f'{args.task} | episode {args.episode:06d} | timestep {index}/{len(frames)-1}',(790,38),.65,(15,15,15),2)
        put(canvas,f'active: {short(active) if active else "completed"}',(790,78),.58,(0,110,220),2)
        dynamic=frame.get('dynamic_edges',[])
        put(canvas,f'scene nodes={len(scene_nodes)} dynamic edges={len(dynamic)} task nodes={len(task_nodes)}',(790,116),.48)
        put(canvas,'ORACLE CURRENT GRAPH G_t (aligned to RGB timestep)',(790,160),.52,(130,40,40),2)
        put(canvas,'gray=static/task | red=dynamic | cyan=grounding',(790,202),.45)
        cv2.line(canvas,(0,276),(1536,276),(80,80,80),2)
        put(canvas,'TASK GRAPH + TIMESTEP STATE',(20,304),.54,(20,20,20),2)
        put(canvas,'SCENE GRAPH',(860,304),.54,(20,20,20),2)
        states=frame.get('task_states',{})
        active_ancestors={node_id for node_id,state in states.items() if state=='active'}
        if active: active_ancestors.add(active)
        for source,target,relation in doc['task_graph']['edges']:
            if source in task_pos and target in task_pos:
                edge(canvas,task_pos[source],task_pos[target],relation,(120,120,120))
        for source,target,relation in doc['scene_graph'].get('static_edges',[]):
            if source in scene_pos and target in scene_pos:
                edge(canvas,scene_pos[source],scene_pos[target],relation,(130,130,130))
        for source,target,relation in dynamic:
            if source in scene_pos and target in scene_pos:
                edge(canvas,scene_pos[source],scene_pos[target],relation,(40,40,210),2)
        for task_id,scene_id,relation in doc.get('task_scene_grounding',[]):
            if task_id in task_pos and scene_id in scene_pos:
                edge(canvas,task_pos[task_id],scene_pos[scene_id],relation,(210,140,20),1)
        for node in task_nodes:
            node_id=node['id']; x,y=task_pos[node_id]
            state=states.get(node_id,'pending'); color=STATE_COLORS.get(state,(120,120,120))
            if node_id in active_ancestors: color=STATE_COLORS['active']
            cv2.rectangle(canvas,(x-66,y-17),(x+66,y+17),(255,255,255),-1)
            cv2.rectangle(canvas,(x-66,y-17),(x+66,y+17),color,2)
            put(canvas,short(node_id)[:20],(x-61,y+5),.32,color,1)
        node_state=frame.get('node_state',{})
        for node in scene_nodes:
            node_id=node['id']; x,y=scene_pos[node_id]
            cv2.circle(canvas,(x,y),31,(255,255,255),-1)
            cv2.circle(canvas,(x,y),31,(50,90,160),2)
            put(canvas,short(node_id)[:15],(x-43,y+4),.30,(35,60,120),1)
            state=node_state.get(node_id,{})
            if 'position' in state:
                pos=state['position']; put(canvas,f'{pos[0]:.2f},{pos[1]:.2f}',(x-38,y+45),.27,(75,75,75),1)
        writer.write(canvas)
    writer.release()
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ffmpeg,'-y','-i',str(raw),'-c:v','libx264','-preset','medium','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(args.output)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
    raw.unlink()
    audit={
        'task':args.task,'episode':args.episode,'frames':len(frames),'rgb_frames':dict(zip(CAMERAS,[len(a) for a in arrays])),
        'frame_alignment_ok':len(set(lengths))==1,'active_task_transitions':transitions,
        'scene_nodes':len(scene_nodes),'task_nodes':len(task_nodes),'grounding_edges':len(doc.get('task_scene_grounding',[])),
        'codec':'h264','pixel_format':'yuv420p','output':str(args.output),
    }
    args.output.with_suffix('.audit.json').write_text(json.dumps(audit,indent=2))
    print(json.dumps(audit,indent=2))

if __name__=='__main__': main()
