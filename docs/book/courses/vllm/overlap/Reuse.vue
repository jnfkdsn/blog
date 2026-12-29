<script setup>
import './overlap.css'
import {computed,ref} from 'vue'
const i=ref(0), pages=Array.from({length:9},(_,j)=>j+1)
const loc=computed(()=>16*(8-i.value))
</script>

<template>
<figure class="ve" data-demo="Reuse">
<div class="controls"><button v-for="(title,k) in ['原首块','原第二块','原中间块','原末块']" :key="title" :aria-pressed="i===[0,1,4,8][k]" @click="i=[0,1,4,8][k]">{{title}}</button></div>
<div aria-live="polite">
<div class="subtitle">旧请求　·　输入 144 行<span>状态槽 3</span></div>
<div class="place"><span v-for="p in pages" :key="p" :class="{chosen:p===i+1}">{{p}}</span></div>
<div class="box">撤销后 17 页可用，旧批仍待确认<br/>↓ 新请求重新分配 9 页</div>
<div class="subtitle">新请求　·　输入 144 行<span>状态槽 3</span></div>
<div class="place"><span v-for="p in pages.slice().reverse()" :key="p" :class="{target:p===i+1}">{{p}}</span></div>
<b class="label">物理页 {{i+1}}</b>　写入槽 {{16*(i+1)}}–{{16*(i+1)+15}}
<div class="hint">原来存位置 {{i*16}}–{{i*16+15}}，现在存位置 {{loc}}–{{loc+15}}。两条请求都从逻辑位置 0 开始。</div>
</div>
<figcaption>取自关闭前缀缓存的 reuse 记录。两排按逻辑顺序排列，格中是物理页号。点击按钮追踪同一块内存。</figcaption>
</figure>
</template>
