from dataclasses import dataclass
import heapq
import itertools

@dataclass(frozen=True)
class Maze:
    start: tuple = (0, 0)
    key: tuple = (0, 1)
    door: tuple = (0, 3)
    walls: tuple = ((1, 1), (2, 2), (3, 3))

    def validate(self):
        cells = [self.start, self.key, self.door, *self.walls]
        if len(self.walls) != 3:
            raise ValueError('Enter exactly 3 walls.')
        if any(len(p) != 2 or any(type(v) is not int or v < 0 or v > 4 for v in p) for p in cells):
            raise ValueError('Each position must contain two integers between 0 and 4.')
        if len(set(cells)) != len(cells):
            raise ValueError('The start, key, door, and walls must occupy different cells.')

def distance(a, b):
    return abs(a[0]-b[0]) + abs(a[1]-b[1])

class Search:
    """R1-R5: UCS / A*, explicit four-component states, unit action costs.
    Interpretation: unlock from an adjacent cell, then move through the door.
    Goal is the open-door state (R8); entering the door is still a legal action.
    Run Search pauses at 20 TOTAL expansions; Next Step continues up to 20.
    """
    def __init__(self, maze, algorithm='A*'):
        maze.validate()
        if algorithm not in ('UCS', 'A*'):
            raise ValueError('Unknown algorithm')
        self.maze, self.algorithm = maze, algorithm
        self.initial = (*maze.start, False, False)
        self.best = {self.initial: 0}
        self.parents = {}
        self.heap = []
        self.counter = itertools.count()
        self.closed = set()
        self.history = []
        self.current = None
        self.status = 'ready'
        self.push(self.initial, 0)

    def h(self, s):
        # R2, R4: prescribed Manhattan heuristic, without an unlock surcharge.
        # (Before collecting the key, estimate robot-to-key plus key-to-door distance; afterward estimate robot-to-door distance. An open-door goal has h=0.)
        if s[3]:
            return 0
        p = s[:2]
        return distance(p, self.maze.door) if s[2] else distance(p, self.maze.key) + distance(self.maze.key, self.maze.door)

    def push(self, s, g):
        # R3: UCS orders only by g. FIFO insertion order breaks ties.
        # (A* adds h to g; the increasing insertion counter makes equal-priority choices deterministic.)
        priority = g + (self.h(s) if self.algorithm == 'A*' else 0)
        heapq.heappush(self.heap, (priority, next(self.counter), g, s))

    def fringe(self):
        # R6: hide outdated heap records; show every active waiting state.
        # (A better route may leave an obsolete entry in the heap; only the current cheapest unexpanded entry is displayed.)
        return [(s, g, self.h(s), g+self.h(s)) for _, _, g, s in sorted(self.heap)
                if s not in self.closed and self.best.get(s) == g]

    # R1 / problem rules: legal actions, key pickup, locked door and cost model.
    # (Reject walls and out-of-bounds moves. Entering the key cell sets the key flag; carrying the key allows unlocking from an adjacent cell.)
    def successors(self, s):
        r, c, key, opened = s
        for action, dr, dc in [('Up', -1, 0), ('Down', 1, 0), ('Left', 0, -1), ('Right', 0, 1)]:
            p = (r+dr, c+dc)
            if not (0 <= p[0] < 5 and 0 <= p[1] < 5) or p in self.maze.walls:
                continue
            if p == self.maze.door and not opened:
                continue
            yield action, (*p, key or p == self.maze.key, opened)
        if key and not opened and distance((r, c), self.maze.door) == 1:
            yield 'Unlock Door', (r, c, key, True)

    def step(self):
        # R7: discard stale records internally but expand exactly one real node.
        # (Removing obsolete heap entries does not count as an expansion; one valid selected state produces one history record.)
        if self.status in ('success', 'limit', 'no_solution'):
            return None
        while self.heap:
            _, _, g, s = heapq.heappop(self.heap)
            if s not in self.closed and self.best.get(s) == g:
                break
        else:
            self.status = 'no_solution'
            return None
        self.current = s
        self.closed.add(s)
        entry = dict(step=len(self.history)+1, state=s, g=g, h=self.h(s), f=g+self.h(s), alternatives=[], note='')
        if s[3]:
            self.status, entry['note'] = 'success', 'Door opened; goal reached.'
        else:
            for action, child in self.successors(s):
                cost = g+1
                accepted = cost < self.best.get(child, float('inf')) and child not in self.closed
                entry['alternatives'].append((action, child, cost, self.h(child), cost+self.h(child), accepted))
                if accepted:
                    self.best[child] = cost
                    self.parents[child] = (s, action)
                    self.push(child, cost)
            previous = self.parents.get(s)
            if previous and not previous[0][2] and s[2]:
                entry['note'] = 'Key collected. '
            if any(a[0] == 'Unlock Door' for a in entry['alternatives']):
                entry['note'] += 'Unlock Door action available.'
            if not entry['note']:
                entry['note'] = 'Legal moves evaluated; cheapest paths retained.'
            self.status = 'running'
        entry['fringe'] = self.fringe()
        self.history.append(entry)
        if self.status != 'success':
            if not entry['fringe']:
                self.status = 'no_solution'
            elif len(self.history) >= 20:
                self.status = 'limit'
        return entry

    def path(self):
        # R8: reconstruct actions and states, including the separate unlock cost.
        # (Follow parent links backward from the goal, then reverse them to obtain the solution in start-to-goal order.)
        if self.status != 'success':
            return []
        s, result = self.current, []
        while s != self.initial:
            parent, action = self.parents[s]
            result.append((action, s))
            s = parent
        return [('Start', self.initial)] + list(reversed(result))

def launch():
    """Reference-inspired UI: maze left, controls right, search table below."""
    import os
    import tempfile
    os.chdir(tempfile.gettempdir())
    import tkinter as tk
    from tkinter import ttk, messagebox
    root = tk.Tk()
    root.title('KEY MAZE - Ivy Garden')
    root.geometry('1180x790')
    root.minsize(1120, 740)
    bg, panel, field = '#081f18', '#123428', '#214b38'
    cyan, white, muted, gold = '#b5e6a2', '#eff8e9', '#adccb4', '#f1d16f'
    root.configure(bg=bg)
    style = ttk.Style(root)
    style.theme_use('clam')
    style.configure('TFrame', background=bg)
    style.configure('Panel.TFrame', background=panel)
    style.configure('TLabel', background=panel, foreground=white, font=('Arial',11))
    style.configure('Title.TLabel', background=bg, foreground=cyan, font=('Arial',22,'bold'))
    style.configure('Header.TLabel', background=panel, foreground=white, font=('Arial',12,'bold'))
    style.configure('TEntry', fieldbackground=field, foreground=white, insertcolor=white, padding=5, bordercolor='#60845b', lightcolor=field, darkcolor=field)
    style.configure('TCombobox', fieldbackground=field, background=field, foreground=white, arrowcolor=cyan, padding=5)
    style.map('TCombobox', fieldbackground=[('readonly',field)], foreground=[('readonly',white)])
    style.configure('TButton', background=field, foreground=white, font=('Arial',10,'bold'), padding=6, bordercolor='#60845b', lightcolor=field, darkcolor=field, focuscolor=cyan)
    style.map('TButton', background=[('active','#396c4b')])
    style.configure('Run.TButton', background='#326b45', foreground=white)
    style.configure('Next.TButton', background='#49753d', foreground=gold)
    style.configure('Treeview', background=panel, fieldbackground=panel, foreground=white, rowheight=26, font=('Arial',10))
    style.configure('Treeview.Heading', background=field, foreground=white, font=('Arial',10,'bold'))
    style.map('Treeview', background=[('selected','#386447')])
    style.configure('TLabelframe', background=panel, bordercolor='#52715a')
    style.configure('TLabelframe.Label', background=panel, foreground=cyan, font=('Arial',12,'bold'))
    outer = ttk.Frame(root, padding=10); outer.pack(fill='both', expand=True)
    outer.columnconfigure(0,weight=1)
    outer.rowconfigure(4,weight=1,minsize=105)
    outer.rowconfigure(5,weight=1,minsize=105)
    ttk.Label(outer,text='KEY MAZE — Search Simulator',style='Title.TLabel').grid(row=0,column=0,sticky='w')
    tk.Label(outer,text='Collect the key, then unlock the door. • Ivy Garden',bg=bg,fg=muted,font=('Arial',11)).grid(row=1,column=0,sticky='w',pady=(0,5))
    # UI1: labeled maze, legend; UI2: six position inputs and algorithm selector.
    # (Rows and columns are numbered 0 to 4; the legend identifies each maze element.)
    top=ttk.Frame(outer); top.grid(row=2,column=0,sticky='ew')
    left=ttk.LabelFrame(top,text=' Maze Grid (5 × 5) ',padding=5); left.pack(side='left',fill='both',padx=(0,12))
    canvas=tk.Canvas(left,width=528,height=330,bg=panel,highlightthickness=0); canvas.pack()
    right=ttk.LabelFrame(top,text=' Algorithm & Controls ',padding=5); right.pack(side='left',fill='both',expand=True)
    alg=tk.StringVar(value='A*')
    ttk.Label(right,text='Search Algorithm').grid(row=0,column=0,sticky='w')
    chooser=ttk.Combobox(right,textvariable=alg,values=['A*','UCS'],state='readonly',width=11)
    chooser.grid(row=1,column=0,sticky='ew',pady=(2,4))
    ttk.Label(right,text='A*: f = g + h\nUCS: lowest g first',foreground=cyan).grid(row=0,column=1,rowspan=2,padx=12,sticky='w')
    # UI2: editable maze dialog keeps all six inputs accessible on small displays.
    # (The six entries are the start, key, door, and three wall positions; Apply & Reset validates and applies them.)
    defaults=[('Start','0,0'),('Key','0,4'),('Door','2,3'),('Wall 1','0,2'),('Wall 2','1,1'),('Wall 3','3,1')]
    values={label:tk.StringVar(value=default) for label,default in defaults}
    maze_summary=tk.StringVar()
    def edit_maze():
        dialog=tk.Toplevel(root); dialog.title('Maze Positions'); dialog.configure(bg=panel)
        dialog.resizable(False,False); dialog.transient(root); dialog.grab_set()
        form=ttk.Frame(dialog,style='Panel.TFrame',padding=18); form.pack()
        ttk.Label(form,text='Enter row,column. Each coordinate must be 0–4.').grid(row=0,column=0,columnspan=2,pady=(0,12))
        local={}
        for i,(label,_) in enumerate(defaults,1):
            ttk.Label(form,text=label).grid(row=i,column=0,sticky='w',padx=(0,20),pady=4)
            value=tk.StringVar(value=values[label].get()); local[label]=value
            ttk.Entry(form,textvariable=value,width=18).grid(row=i,column=1,pady=4)
        def preset(simple):
            data=['0,0','0,1','0,3','1,1','2,2','3,3'] if simple else [v for _,v in defaults]
            for value,text in zip(local.values(),data): value.set(text)
        def apply():
            try:
                points=[tuple(int(x.strip()) for x in v.get().split(',')) for v in local.values()]
                Maze(points[0],points[1],points[2],tuple(points[3:])).validate()
            except ValueError as exc: messagebox.showerror('Invalid input',str(exc),parent=dialog); return
            for label,value in local.items(): values[label].set(value.get())
            reset(); dialog.destroy()
        ttk.Button(form,text='Reference Example',command=lambda:preset(False)).grid(row=7,column=0,pady=(10,4))
        ttk.Button(form,text='Simple Demo',command=lambda:preset(True)).grid(row=7,column=1,pady=(10,4))
        ttk.Button(form,text='Apply & Reset',command=apply,style='Run.TButton').grid(row=8,column=0,columnspan=2,sticky='ew',pady=(6,0))
    setup=ttk.Frame(right,style='Panel.TFrame'); setup.grid(row=2,column=0,columnspan=3,sticky='ew')
    ttk.Button(setup,text='Edit Maze / Positions',command=edit_maze).pack(side='left',padx=(0,10))
    ttk.Label(setup,textvariable=maze_summary,font=('Arial',9)).pack(side='left')
    notice=tk.StringVar(value='Ready. Choose an algorithm, then press Next Step.')
    # UI3: separate status fields, matching the reference's position/status cards.
    # (These fields describe the currently expanded search state, which may belong to a different branch than the preceding state.)
    statuscards=ttk.Frame(right,style='Panel.TFrame')
    statuscards.grid(row=3,column=0,columnspan=3,sticky='ew',pady=3)
    card_values=[]
    for label in ('Current Position','Nodes Expanded','Key / Door'):
        card=ttk.LabelFrame(statuscards,text=' '+label+' ',padding=4)
        card.pack(side='left',fill='both',expand=True,padx=(0,6))
        value=tk.StringVar(value='-'); card_values.append(value)
        ttk.Label(card,textvariable=value,foreground=gold,font=('Arial',11,'bold')).pack(anchor='w')
    controls=ttk.Frame(right,style='Panel.TFrame'); controls.grid(row=4,column=0,columnspan=3,sticky='ew',pady=3)
    ttk.Label(right,text='Current Node Details',style='Header.TLabel').grid(row=5,column=0,columnspan=3,sticky='w',pady=(4,2))
    detail_fields=ttk.Frame(right,style='Panel.TFrame')
    detail_fields.grid(row=6,column=0,columnspan=3,sticky='ew')
    detail_values=[]
    for label in ('State (r,c,key,door)','g(n)','h(n)','f(n)'):
        frame=ttk.Frame(detail_fields,style='Panel.TFrame')
        frame.pack(side='left',fill='x',expand=True,padx=(0,10))
        ttk.Label(frame,text=label,foreground=muted,font=('Arial',9)).pack(anchor='w')
        value=tk.StringVar(value='-'); detail_values.append(value)
        ttk.Label(frame,textvariable=value,foreground=white,font=('Arial',10,'bold')).pack(anchor='w',pady=2)
    # R8: dedicated solution area, independent of the selected search-log row.
    # (The final cost and complete action/state sequence remain visible after success.)
    solution_frame=ttk.LabelFrame(right,text=' Solution Path & Total Cost ',padding=4)
    solution_frame.grid(row=7,column=0,columnspan=3,sticky='ew',pady=(4,0))
    total_cost=tk.StringVar(value='Total cost: -')
    ttk.Label(solution_frame,textvariable=total_cost,foreground=gold,font=('Arial',12,'bold')).pack(anchor='w',pady=(0,2))
    solution_body=ttk.Frame(solution_frame,style='Panel.TFrame'); solution_body.pack(fill='both',expand=True)
    solution_box=tk.Text(solution_body,width=42,height=2,bg=panel,fg=white,insertbackground=white,relief='flat',wrap='word',font=('Menlo',9),state='disabled')
    solution_scroll=ttk.Scrollbar(solution_body,command=solution_box.yview)
    solution_box.configure(yscrollcommand=solution_scroll.set)
    solution_scroll.pack(side='right',fill='y'); solution_box.pack(fill='both',expand=True)
    right.columnconfigure(0,weight=1)
    tk.Label(outer,text='Coordinates: row,column (0–4). Apply changed inputs with Reset.  |  Run Search: 20 total expansions; Next Step: up to 20.',bg=bg,fg=muted,font=('Arial',10)).grid(row=3,column=0,sticky='w',pady=4)
    # UI4 / R6: log rows plus full alternatives and historical fringe below.
    # (Selecting a log row reveals that expansion's generated states, costs, and fringe without advancing the search.)
    lower=ttk.LabelFrame(outer,text=' Search Log ',padding=8); lower.grid(row=4,column=0,sticky='nsew')
    columns=('step','state','g','h','f','action','notes','fringe')
    table=ttk.Treeview(lower,columns=columns,show='headings',height=3)
    for col,label,width in zip(columns,['Step','Expanded State (r,c,key,door)','g(n)','h(n)','f(n)','Action','Notes','Fringe'],[42,180,40,40,40,95,265,60]):
        table.heading(col,text=label); table.column(col,width=width,minwidth=40,stretch=col in ('state','notes'))
    scrollbar=ttk.Scrollbar(lower,orient='vertical',command=table.yview); table.configure(yscrollcommand=scrollbar.set)
    scrollbar.pack(side='right',fill='y'); table.pack(fill='both',expand=True)
    bottom=ttk.Frame(outer); bottom.grid(row=5,column=0,sticky='nsew',pady=(6,0))
    alternatives_box=ttk.LabelFrame(bottom,text=' Alternatives / Selected Step ',padding=6); alternatives_box.pack(side='left',fill='both',expand=True,padx=(0,8))
    fringe_box=ttk.LabelFrame(bottom,text=' Fringe • waiting states in selection order ',padding=6); fringe_box.pack(side='left',fill='both',expand=True)
    def textpanel(parent,width):
        box=tk.Text(parent,width=width,height=4,bg=panel,fg=white,insertbackground=white,relief='flat',wrap='word',font=('Menlo',9))
        scroll=ttk.Scrollbar(parent,command=box.yview); box.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right',fill='y'); box.pack(fill='both',expand=True)
        return box
    altbox=textpanel(alternatives_box,57); fringebox=textpanel(fringe_box,48)
    tk.Label(outer,textvariable=notice,bg=bg,fg=cyan,anchor='w',font=('Arial',10)).grid(row=6,column=0,sticky='ew',pady=(4,0))
    engine=None; auto=False; generation=0; dirty=False
    def put(box,text):
        box.configure(state='normal'); box.delete('1.0','end'); box.insert('end',text); box.configure(state='disabled')
    def short(s): return f'({s[0]},{s[1]},{"T" if s[2] else "F"},{"T" if s[3] else "F"})'
    def update_solution():
        # R8: display a solution only after the goal is selected for expansion.
        # (A paused, exhausted, or limited search must not display a partial path as a solution.)
        if engine.status=='success':
            total_cost.set(f'Total cost: {engine.best[engine.current]}')
            # (Show only coordinates for movement, and name the final unlocking action.)
            steps=[f'Unlock Door ({state[0]}, {state[1]})' if action=='Unlock Door'
                   else f'({state[0]}, {state[1]})' for action,state in engine.path()]
            put(solution_box,'SOLUTION FOUND — Door opened!\n'+' → '.join(steps))
        else:
            total_cost.set('Total cost: -')
            if engine.status=='limit':
                text='No solution found within 20 expansions.'
            elif engine.status=='no_solution':
                text='No solution exists (the fringe is empty).'
            elif engine.status=='running' and len(engine.history)>=20:
                text='No solution yet. Use Next Step to continue.'
            elif engine.status=='running':
                text='Search in progress. The final solution will appear here.'
            else:
                text='Run the search to find a solution.'
            put(solution_box,text)
    def icon(kind,x,y,scale=1):
        # Portable vector icons; no fonts, images or external assets needed.
        def line(coords,**kw): canvas.create_line(*[v*scale+(x if i%2==0 else y) for i,v in enumerate(coords)],**kw)
        def rect(a,b,c,d,**kw): canvas.create_rectangle(x+a*scale,y+b*scale,x+c*scale,y+d*scale,**kw)
        if kind=='robot':
            # Cosmetic only: pastel pink/lilac robot, with blush and a heart badge.
            # The same icon is used on the grid and in the legend (UI1).
            pink, lilac, edge = '#f8bbdf', '#c8a5ef', '#ed9bd4'
            def oval(a,b,c,d,**kw):
                canvas.create_oval(x+a*scale,y+b*scale,x+c*scale,y+d*scale,**kw)
            def rounded(a,b,c,d,r,**kw):
                pts=[a+r,b,c-r,b,c,b,c,b+r,c,d-r,c,d,c-r,d,a+r,d,a,d,a,d-r,a,b+r,a,b]
                canvas.create_polygon(*[v*scale+(x if i%2==0 else y) for i,v in enumerate(pts)],smooth=True,splinesteps=16,**kw)
            # Feet, arms and a small soft body.
            oval(-11,14,-2,20,fill=lilac,outline=edge)
            oval(2,14,11,20,fill=lilac,outline=edge)
            rounded(-10,5,10,17,4,fill=pink,outline=edge,width=1)
            oval(-19,1,-12,11,fill=lilac,outline=edge)
            oval(12,1,19,11,fill=lilac,outline=edge)
            # Antenna and head, all within the 43-pixel maze cell.
            line([0,-11,0,-17],fill=lilac,width=2)
            oval(-3,-20,3,-14,fill='#ffc9e8',outline=edge)
            rounded(-16,-12,16,10,7,fill=lilac,outline='#f7d7f0',width=1.5)
            rounded(-12,-8,12,6,5,fill='#302044',outline='#8d64ad',width=1)
            # Bright eyes, highlights, rosy cheeks and a tiny smile.
            for dx in (-5,5):
                oval(dx-2,-5,dx+2,0,fill='#ffe7fa',outline='')
                oval(dx-.8,-4.5,dx+.6,-3,fill='#ffffff',outline='')
            oval(-10,0,-6,2.5,fill='#ed8fbd',outline='')
            oval(6,0,10,2.5,fill='#ed8fbd',outline='')
            canvas.create_arc(x-3*scale,y-1*scale,x+3*scale,y+3*scale,start=200,extent=140,style='arc',outline='#f9caeb',width=1.3)
            # Heart badge, drawn as vectors (no external image dependency).
            heart=[-4,10,-3,8,-1,8,0,9,1,8,3,8,4,10,0,14]
            canvas.create_polygon(*[v*scale+(x if i%2==0 else y) for i,v in enumerate(heart)],fill='#d950a2',outline='',smooth=True)
        elif kind=='key':
            canvas.create_oval(x-15*scale,y-1*scale,x-2*scale,y+12*scale,outline=gold,width=3)
            line([-3,1,12,-14],fill=gold,width=4); line([7,-9,13,-3],fill=gold,width=3); line([11,-13,17,-7],fill=gold,width=3)
        elif kind in ('locked','open'):
            canvas.create_arc(x-9*scale,y-16*scale,x+9*scale,y+5*scale,start=0 if kind=='locked' else 30,extent=180,outline=white,width=2,style='arc')
            rect(-11,-4,11,14,fill='#b94147' if kind=='locked' else '#16836d',outline='#ff8585' if kind=='locked' else cyan,width=2)
            line([0,2,0,8],fill=white,width=2)
        elif kind=='wall':
            # Blocked ivy tile: dark backing, climbing stems and layered leaves.
            rect(-18,-18,18,18,fill='#163a21',outline='#70904f',width=1.5)
            line([-16,13,-9,7,-6,-2,2,-8,7,-17],fill='#a8c77c',width=2.3,smooth=True)
            line([-3,18,1,9,7,3,12,-7,17,-12],fill='#7da85d',width=2,smooth=True)
            def leaf(cx,cy,flip,color):
                pts=[cx,cy,cx-8*flip,cy-2,cx-10*flip,cy-8,cx-3*flip,cy-7,cx,cy]
                canvas.create_polygon(*[v*scale+(x if i%2==0 else y) for i,v in enumerate(pts)],fill=color,outline='#234f2c',smooth=True)
                line([cx,cy,cx-7*flip,cy-5],fill='#b3cf82',width=.8)
            for cx,cy,flip,color in [(-10,8,1,'#73a858'),(-7,0,-1,'#94bb69'),(1,-7,1,'#5d9548'),(7,-14,-1,'#a3c677'),(1,10,1,'#a4c477'),(7,2,-1,'#659b4e'),(12,-6,1,'#88b666'),(-3,17,-1,'#60934d')]:
                leaf(cx,cy,flip,color)
    def draw(s):
        canvas.delete('all'); cell=61; x0=30; y0=30
        pathcells={t[:2] for _,t in engine.path()}
        for i in range(5):
            canvas.create_text(x0+i*cell+29,14,text=str(i),fill=white,font=('Arial',10))
            canvas.create_text(12,y0+i*cell+29,text=str(i),fill=white,font=('Arial',10))
            for j in range(5):
                p=(i,j); x=x0+j*cell; y=y0+i*cell
                fill='#416846' if p in pathcells else '#1a402f'
                canvas.create_rectangle(x,y,x+57,y+57,fill=fill,outline=cyan if p==s[:2] else '#52735a',width=2 if p==s[:2] else 1)
                canvas.create_line(x+3,y+55,x+55,y+55,fill='#0b251b')
                canvas.create_line(x+3,y+2,x+54,y+2,fill='#315d41')
                if p in engine.maze.walls: icon('wall',x+29,y+29,1.4)
                elif p==s[:2]: icon('robot',x+29,y+29,1.3)
                elif p==engine.maze.key and not s[2]: icon('key',x+29,y+29,1.25)
                elif p==engine.maze.door: icon('open' if s[3] else 'locked',x+29,y+29,1.25)
        canvas.create_line(350,10,350,342,fill='#52735a')
        canvas.create_text(372,15,text='Legend',fill=white,anchor='w',font=('Arial',11,'bold'))
        for i,(kind,label) in enumerate([('robot','Robot'),('key','Key'),('locked','Locked door'),('wall','Ivy wall'),('empty','Empty cell')]):
            yy=67+i*58
            if kind=='empty': canvas.create_rectangle(366,yy-14,394,yy+14,fill=field,outline='#52735a')
            else: icon(kind,380,yy,.85)
            canvas.create_text(407,yy,text=label,fill=white,anchor='w',font=('Arial',10))
        canvas.scale('all',0,0,0.96,0.96)
    def selected(_=None):
        selection=table.selection()
        if not selection: return
        item=engine.history[int(selection[0])]
        lines=[f"Step {item['step']} • {short(item['state'])}"]
        for action,s,g,h,f,ok in item['alternatives']:
            lines.append(f'{action}: {short(s)} g={g}'+(f' h={h} f={f}' if engine.algorithm=='A*' else '')+(' • added' if ok else ' • discarded'))
        if not item['alternatives']: lines.append('Goal reached; no successors generated.')
        lines.append('Fringe after this step:')
        lines.extend(short(s)+f' g={g}'+(f' h={h} f={f}' if engine.algorithm=='A*' else '') for s,g,h,f in item['fringe'])
        if engine.status=='success': lines.append('\nSolution / total cost '+str(engine.best[engine.current])+':\n'+' → '.join(a+' '+short(s) for a,s in engine.path()))
        put(altbox,'\n'.join(lines))
    table.bind('<<TreeviewSelect>>',selected)
    def refresh():
        s=engine.current or engine.initial; draw(s)
        m=engine.maze
        maze_summary.set(f'Start {m.start}   Key {m.key}   Door {m.door}\nWalls: '+', '.join(str(p) for p in m.walls))
        card_values[0].set(f'Row: {s[0]}   Col: {s[1]}')
        card_values[1].set(f'{len(engine.history)} / 20')
        card_values[2].set(f'Key: {"Yes" if s[2] else "No"}\nDoor: {"Open" if s[3] else "Locked"}')
        g=engine.best[s]
        for value,content in zip(detail_values,[short(s),str(g),str(engine.h(s)) if engine.algorithm=='A*' else '-',str(g+engine.h(s)) if engine.algorithm=='A*' else '-']): value.set(content)
        table.delete(*table.get_children())
        for i,e in enumerate(engine.history):
            action=engine.parents.get(e['state'],(None,'Start'))[1]
            table.insert('', 'end',iid=str(i),values=(e['step'],short(e['state']),e['g'],e['h'] if engine.algorithm=='A*' else '-',e['f'] if engine.algorithm=='A*' else '-',action,e['note'],len(e['fringe'])))
        if engine.history:
            last=str(len(engine.history)-1); table.selection_set(last); table.see(last); selected()
        else: put(altbox,'Select Next Step to expand one state.\nT=True, F=False. State=(row,column,key,door).')
        waiting=engine.fringe()
        put(fringebox,f'Fringe size: {len(waiting)}\n'+'\n'.join(short(s)+f' g={g}'+(f' h={h} f={f}' if engine.algorithm=='A*' else '') for s,g,h,f in waiting))
        messages={'ready':'Ready. Press Next Step or Run Search.','running':'Search in progress.','success':f'Door opened! Solution cost: {g}. See Solution Path & Total Cost.','limit':'20 expansions reached. Goal was not reached within the limit.','no_solution':'Fringe is empty. No solution exists for these inputs.'}
        notice.set(messages[engine.status])
        update_solution()
        update_buttons()
    def reset():
        nonlocal engine,auto,generation,dirty
        auto=False; generation+=1
        try:
            points=[tuple(int(x.strip()) for x in values[k].get().split(',')) for k in values]
            candidate=Search(Maze(points[0],points[1],points[2],tuple(points[3:])),alg.get())
        except ValueError as exc:
            messagebox.showerror('Invalid input',str(exc))
            if engine is not None: update_buttons()
            return
        dirty=False; engine=candidate; refresh()
    def step():
        if auto: return
        engine.step(); refresh()
    # UI2: Run Search stops at 20 total expansions; R5 permits Next Step to 20.
    # (The automatic limit counts all expansions already performed; Next Step shares the same overall limit of 20.)
    def run():
        nonlocal auto
        if auto: return
        if len(engine.history)>=20:
            notice.set('Run Search pauses at 20 total expansions. Use Next Step to continue to 20.'); return
        auto=True; token=generation
        next_button.configure(state='disabled'); run_button.configure(state='disabled')
        def tick():
            nonlocal auto
            if token!=generation: return
            if engine.status in ('success','limit','no_solution') or len(engine.history)>=20:
                auto=False
                update_buttons()
                if engine.status=='running': notice.set('Paused at 20 expansions. Use Next Step to continue to 20.')
                return
            engine.step(); refresh(); root.after(450,tick)
        tick()
    run_button=ttk.Button(controls,text='▶ Run Search',command=run,style='Run.TButton')
    next_button=ttk.Button(controls,text='▶▶ Next Step',command=step,style='Next.TButton')
    reset_button=ttk.Button(controls,text='↻ Reset',command=reset)
    for button in (run_button,next_button,reset_button): button.pack(side='left',padx=(0,8))
    def update_buttons():
        terminal=engine.status in ('success','limit','no_solution')
        next_button.configure(state='disabled' if terminal or auto or dirty else 'normal')
        run_button.configure(state='disabled' if terminal or auto or dirty or len(engine.history)>=20 else 'normal')
    def inputs_changed(*_):
        nonlocal auto,generation,dirty
        auto=False; generation+=1; dirty=True
        update_buttons()
        notice.set('Inputs changed. Press Reset to apply the new maze / algorithm.')
    for variable in [alg,*values.values()]: variable.trace_add('write',inputs_changed)
    reset(); root.mainloop()

if __name__=='__main__':
    launch()