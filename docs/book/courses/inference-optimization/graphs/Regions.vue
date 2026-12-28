<script setup>
import { ref, computed } from "vue"
import "../capture/panels.css"
const method=ref(1)
const ways=[
 ['一起重放',['图内取行','图内归一化','图内投影'],[1,1,1],'一张图保留三个操作之间的地址关系。'],
 ['分段并复制',['左图取行','普通归一化','复制到 middle','右图投影'],[1,0,0,2],'右图总是从 middle 读取，复制提供新的 8192 字节。'],
 ['只改变量名',['左图取行','普通归一化','改绑变量','右图投影'],[1,0,-1,2],'右图继续读原缓冲。假设仍持有旧存储，其中的值并未随变量更新。'],
 ['直接写入',['左图取行','归一化写入 middle','右图投影'],[1,0,2],'假设算子支持指定输出且可以覆盖旧值，这条路径能省去复制。']
]
const route=computed(()=>ways[method.value])
</script>

<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">右图从哪一块存储读数</div>
    <div class="controls"><button v-for="(s,i) in ways" :key="i" :aria-pressed="method===i" @click="method=i">{{s[0]}}</button></div>
    <div aria-live="polite">
      <div class="strip"><div v-for="(v,i) in route[1]" :key="v" :class="{on:route[2][i]>0,bad:route[2][i]===-1}">{{v}}</div></div>
      <div class="readout" v-if="method">
        <span>本轮归一化结果</span><strong>{{method===2?'↛':'→'}} middle</strong><span>→ 右图读{{method===2?'旧':'新'}}值</span>
      </div>
      <div class="result">{{route[3]}}</div>
    </div>
  </div>
  <figcaption>按执行顺序排列，着色表示捕获范围。前两种是实际程序，后两种用于推演地址变化。</figcaption>
</figure>
</template>

<style scoped>
.strip{display:flex;gap:4px}.strip div{border-radius:5px;padding:8px 2px;flex:1;text-align:center;background:var(--box)}.strip .on{background:var(--sel);color:var(--tone)}.strip .bad{color:var(--alert)}@media(max-width:490px){.strip{flex-direction:column}}
</style>
