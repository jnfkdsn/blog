<script setup>
import './overlap.css'
import {computed,ref} from 'vue'
const i=ref(0), limit=ref(3)
const paths=[['一批，含两项草稿',1],['三批普通解码',3]]
const h=computed(()=>paths[i.value][1])
</script>

<template>
<figure class="ve" data-demo="Ceiling">
<div class="controls"><button v-for="([name],j) in paths" :key="name" :aria-pressed="j===i" @click="i=j">{{name}}</button></div>
<div class="rack"><span v-for="x in 3" :key="x" class="cell" :class="x<=h?'active':'past'">{{x<=h?'保底一项':'可能拒绝'}}</span></div>
<div class="dim">按可保证的数量着色，不表示候选被接受的顺序。</div>
<div class="note">生成上限</div>
<div class="controls"><button v-for="m in [2,3,4]" :key="m" :aria-pressed="limit===m" @click="limit=m">{{m}} 项</button></div>
<div aria-live="polite">
<div class="box">C + 1 − P = 18 + 1 − 3 = 16<br/>再加 {{h}} 项，至少可达 {{16+h}}<br/>目标长度 16 + {{limit}} = {{16+limit}}</div>
<div class="hint label">{{h>=limit?'长度已足，不再安排':'仅凭长度仍不能排除下一步'}}</div>
</div>
<figcaption>把长度和占位数作为独立输入，比较长度判断。上限 3 对照实际函数，其他上限按公式推演。图中没有检查这些计数能否由一次真实调度产生。</figcaption>
</figure>
</template>
