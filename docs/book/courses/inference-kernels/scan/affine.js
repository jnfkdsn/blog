export const rows=[[2,1],[3,4],[1,-2],[2,0],[-1,1],[2,2],[1,3],[2,-1]]
export const join=([a,b],[c,d])=>[c*a,c*b+d]
export const segment=(l,r)=>rows.slice(l,r).reduce(join,[1,0])
export const pair=p=>'('+p.join(', ')+')'
