"""Create the human-readable comparison from frozen reports and independent Blender renders."""
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from surface.agent import Session

ROOT=Path(__file__).resolve().parents[1]/"validation/arm-eval-021"


def summary():
    rows={}
    for k,name in (("A","KayKit Mage"),("B","Seed-san"),("C","VRM1 Constraint Twist")):
        s=Session(ROOT/f"final-{k}");h=s.header()
        score=json.loads((s.folder/f"score-rev-{h['revision']:03}.json").read_text(encoding="utf-8"))
        delivery=score["finalDelivery"]
        row={"character":name,"finalDelivery":delivery,"revision":h["revision"],"sourceSnapshotSHA256":score["assetSHA256"],
             "status":score["status"],"modelCalls":json.loads((s.folder/"transport.json").read_text())["toolCalls"],
             "landmarks":score["landmarks"]}
        if delivery["paint"]:
            vis=json.loads((s.folder/"exterior-visibility.json").read_text())
            row.update(measurements=score["paint"][delivery["paint"]],wholeModelVisibility=vis,
                       GLB=score["verifiedExports"][delivery["file"]],
                       blender=json.loads((s.folder/"blender.json").read_text(encoding="utf-8")))
        rows[k]=row
    (ROOT/"results.json").write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding="utf-8")
    return rows


def figure(rows):
    im=Image.new("RGB",(1500,864),"#eef3f3");draw=ImageDraw.Draw(im)
    fonts=Path("C:/Windows/Fonts")
    def text(x,y,what,size=18,shade="#19363d",bold=False):
        f=ImageFont.truetype(str(fonts/("msyhbd.ttc" if bold else "msyh.ttc")),size)
        draw.text((x,y),what,font=f,fill=shade)
    def picture(path,xy,wh):
        pic=ImageOps.contain(Image.open(path).convert("RGB"),wh)
        x,y=xy;w,h=wh
        draw.rectangle((x,y,x+w,y+h),fill="#454f5c")
        im.paste(pic,(round(x+(w-pic.width)/2),round(y+(h-pic.height)/2)))
    text(32,18,"匿名角色上臂贴绘 · 发布版复测",33,bold=True)
    text(33,70,"相同自然语言任务与银龙素材。先保存自动输出，再与原始骨架、蒙皮权重独立核对。",18,"#49676f")
    for i,k in enumerate(("A","B")):
        y=114+310*i;r=rows[k];m=r["measurements"];v=r["wholeModelVisibility"]
        draw.rounded_rectangle((24,y,1476,y+290),12,fill="white")
        text(46,y+14,r["character"],23,bold=True)
        text(46,y+53,"完整导出",15,"#537078")
        picture(ROOT/f"final-{k}/blender-character.png",(45,y+79),(180,192))
        text(246,y+53,"隔离材质表面 · 两个观察方向",15,"#537078")
        picture(ROOT/f"final-{k}/blender-detail.png",(245,y+79),(349,192))
        picture(ROOT/f"final-{k}/blender-reverse.png",(602,y+79),(349,192))
        text(989,y+54,f"参考上臂上的路径　{m['pathOnUpperArm']:.1%}",22,bold=True)
        text(989,y+102,f"参考上臂上的墨迹　{m['inkAreaOnUpperArm']:.1%}",20)
        text(989,y+146,f"实测绕行　{abs(m['measuredWindings']):.3f} 圈",18)
        text(989,y+184,f"轴向跨度 / 骨长　{m['axialSpanFractionOfUpperArm']:.1%}",18)
        text(989,y+222,f"整模多方向可见墨迹　约 {v['visibleFromAnyTestedDirection']:.1%}",17,"#537078")
    draw.rounded_rectangle((24,738,1476,826),12,fill="#dce7e7")
    text(45,751,"额外冻结盲测 · pixiv：未导出",21,bold=True)
    text(45,788,"所选上臂在允许的肩侧站位存在真实缺口，两边相距约 96.8 mm。模型保留关节标记并报告阻碍。",16)
    text(32,837,"模型作者：Kay Lousberg、VirtualCast, Inc.、pixiv Inc.  ·  局部图来自 Blender 对最终 GLB 的实际渲染。",14,"#50666d")
    im.save(ROOT/"comparison.png")


if __name__=="__main__":
    figure(summary())
