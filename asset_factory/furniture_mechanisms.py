"""Visual hardware for a rear-hinged case. All coordinates use the case frame."""
from .furniture_casework import box
from .furniture_geometry import number


def hinge_radius(size, split):
    w, d, h = size
    return min(.068*h, .045*d, .02*w, .23*split, .23*(h-split))


def case_mechanism(size, plan, parts, split, gap, wall, front, rear):
    from .furniture_housings import part

    w, d, h = size
    spec = plan["mechanism"]
    hinges = spec["hinges"]
    if type(hinges) is not int or not 1 <= hinges <= 4:
        raise ValueError("mechanism.hinges 需要 1–4 个实际铰链")
    angle = number(spec["open_deg"], 45, 180, "mechanism.open_deg")
    r = hinge_radius(size, split)
    axis_y, back = d/2-r, d/2-rear
    axis_z = split+gap/2
    pitch = min(.085*w, w/(hinges*4))
    clearance = min(.12*r, pitch*.025)
    hinge_sets, latch_sets, gaps, motions = [], [], [], []

    def cylinder(length, radius, x=0., cut=False):
        return {**box([2*radius, 2*radius, length], [x,0,0], op="cut" if cut else "add"),
                "shape":"cylinder","radial_segments":32,"rotation_deg":[0,90,0]}

    for i in range(hinges):
        x = (i/(hinges-1)-.5)*w*.725 if hinges>1 else 0.
        axis = [x, axis_y, axis_z]
        names = []
        for j, (offset, direction) in enumerate(((-pitch,-1),(0.,1),(pitch,-1))):
            length = pitch-clearance
            foot_h = min(2.4*r, (.65 if direction<0 else .58)*(split if direction<0 else h-split))
            owner = "base" if direction<0 else "cover"
            name = f"hinge_{i+1}_{('left','moving','right')[j]}"
            origin = [x+offset,axis_y,axis_z]
            distance = axis_y-back
            # One connected leaf with a bored barrel, and a pad seated on the housing.
            ops = [cylinder(length,r),
                   box([length,distance,.72*r], [0,-distance/2, direction*.56*r]),
                   box([length,.35*r,foot_h], [0,-distance+.175*r,direction*(foot_h/2+.25*r)]),
                   cylinder(length+2*clearance,.56*r,cut=True)]
            parts.append(part(name,owner,"hinge_leaf",origin,*ops))
            names.append(name)
        pin = f"hinge_{i+1}_pin"
        parts.append(part(pin,"base","hinge_pin",axis,cylinder(3*pitch,.45*r)))
        gaps.append({"a":pin,"b":names[1],"min_m":.075*r})
        hinge_sets.append({"fixed": [names[0],names[2]], "moving":names[1],"pin":pin,"axis_m":axis})
    count = plan["latches"]
    if count:
        width = min(.072*w,w/(count*4))
        outer = .445*w-width/2
        if plan["carry_width"]:
            handle=plan["carry_width"]*w
            notch=handle+min(w*.12,(w-handle)*.7)
            inner=notch/2+width*.55
            seats=(count+1)//2
            if outer-inner<max(0,seats-1)*width*1.05:
                raise ValueError("前侧提手占用卡舌安装区，请修订提手或卡扣布局")
            middle=min(outer,max(inner,.3875*w))
            centers=[]
            for sign,number_on_side in ((-1,seats),(1,count-seats)):
                for j in range(number_on_side):
                    offset=middle if number_on_side==1 else inner+(outer-inner)*j/(number_on_side-1)
                    centers.append(sign*offset)
        else:
            centers=[(i/(count-1)-.5)*min(.775*w,2*outer) if count>1 else 0. for i in range(count)]
    for i,x in enumerate(centers if count else []):
        z0 = split-min(.45*split,5*wall)
        tongue_y = front-2.55*wall
        hook_z = split+gap+1.7*wall
        tongue, keeper = f"snap_{i+1}_tongue",f"snap_{i+1}_keeper"
        span = hook_z-z0
        # The toe reaches underneath the ramp with a positive closed-state gap.
        tooth = box([width,.98*wall,.80*wall],[0,.54*wall,span])
        ramp = box([width*1.1,3*wall,2*wall],[0,.85*wall,span+1.28*wall],op="cut")
        ramp["rotation_deg"]=[-30,0,0]
        parts.append(part(tongue,tongue,"snap_tongue",[x,tongue_y,z0],
                          box([width,front-tongue_y,wall],[0,(front-tongue_y)/2,0]),
                          box([width,.62*wall,span],[0,0,span/2]),tooth,ramp))
        reach=front-(tongue_y+.53*wall)
        parts.append(part(keeper,"cover","snap_keeper",[x,front,hook_z-.92*wall],
                          box([width*.90,reach,.70*wall],[0,-reach/2,0])))
        gaps.append({"a":tongue,"b":keeper,"min_m":.10*wall})
        angle_out= min(40., max(15., 190*wall/span))
        motions.append({"owner":tongue,"pivot_m":[x,front,z0-.5*wall],"turn_deg":[angle_out,0,0]})
        latch_sets.append({"tongue":tongue,"keeper":keeper})
    motions.append({"owner":"cover","pivot_m":[0,axis_y,axis_z],"turn_deg":[-angle,0,0],
                    "released_owners":[row["tongue"] for row in latch_sets]})
    style = spec["interior"]
    if style not in ("plain","ribs","tool_tray"):
        raise ValueError("mechanism.interior 需要 plain / ribs / tool_tray")
    if style=="ribs":
        height=min(.43*split,6*wall)
        body=parts[0]
        for fx in (-.25,.25):
            body["solids"].append(box([wall,d*.45,height],[fx*w,.03*d,wall+height/2-split/2-.2*wall]))
    if style=="tool_tray":
        from .furniture_housings import plate
        wells = spec.get("wells")
        if not isinstance(wells,list) or not 1<=len(wells)<=16:
            raise ValueError("模压内托需要按展开图例给出 1–16 个 wells")
        tw,td,th=w*.73,d*.52,split*.43
        ops=[plate([tw,td,th],[0,0,th/2],min(tw,td)*.045)]
        for well in wells:
            x,y=[number(v,0,1,"well.xy") for v in well["xy"]]
            sx,sy=[number(v,.03,.90,"well.wh") for v in well["wh"]]
            if x-sx/2<.03 or x+sx/2>.97 or y-sy/2<.03 or y+sy/2>.97:
                raise ValueError("内托口袋须留外框")
            depth=number(well["depth"],.12,.85,"well.depth")*th
            center=[(x-.5)*tw,(y-.5)*td,th-depth/2+.01*th]
            dims=[sx*tw,sy*td,depth+.02*th]
            shape=well["shape"]
            if shape=="oval":
                cut={**box(dims,center),"shape":"cylinder"}
            elif shape=="rect":
                cut=plate(dims,center,min(dims[:2])*.12)
            else:
                raise ValueError("内托槽形需要 rect 或 oval")
            ops.append({**cut,"op":"cut"})
        parts.append(part("interior_tray","base","tray_insert",[0,.065*d,wall+.03*wall],*ops))
    return gaps,motions,{"hinges":hinge_sets,"snaps":latch_sets,"interior":style,
                         "evidence":spec.get("evidence","由图推定"),"fully_open_deg":angle}
