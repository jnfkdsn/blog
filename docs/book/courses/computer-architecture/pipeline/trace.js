import records from '../../../../../examples/computer-architecture/processor/results/pipeline.json'

export const traces = records
export const stages = ['F','D','X','M','W']
export const hex = v => v.toString(16).padStart(4,'0')
export const src = s => 'x'+s.reg+' = '+s.value+' ← '+(s.via==='RF'?'寄存器堆':s.via==='zero'?'常数 0':s.via+' 中的 '+s.owner+' 号')
export function event(r) {
  const e=r.event
  if (!e) return '无提交'
  if (e.status==='end') return '正常结束'
  if (e.status!=='commit') return '故障 '+e.status+'，PC '+hex(e.pc)
  const a=e.access
  return r.slots[4]+' 号提交，PC → '+hex(e.next_pc)+
    (e.rd?'，x'+e.rd[0]+' ← '+e.rd[1]:'')+
    (a?'，'+(a.kind==='R'?'读':'写')+' ['+hex(a.address)+'] = '+a.value:'')
}
export function action(r) {
  const descriptions={
    'advance':'正常推进','load-use':'保留 F、D，下一拍 X 为空',
    'redirect':'重定向到 '+(r.target==null?'':hex(r.target)),
    'grant':'等端口接受','reply':'已接受，等回应',
    'fetch-port':'数据端占用，保留 F','store-port':'W 写内存，M 暂缓请求',
    'F-stop':'取到终止标记','D-stop':'标记离开 D','X-stop':'标记送入 M',
    'M-stop':r.pins?.error?'失败回应送入 W':'标记送入 W',
    'terminal':'终止','drain':'只推进行进中的指令'
  }
  return descriptions[r.action]+(r.kill.length?'，取消 '+r.kill.join('、')+' 号':'')
}
