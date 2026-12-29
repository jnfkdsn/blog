<script setup>
import { computed, ref } from 'vue'
import './schedule.css'
const k=ref(4)
const pages=[9,10,11,12,14,15,16,17]
const remain=computed(()=>16*(8-k.value))
</script>
<template>
  <figure class="ve" aria-label="第三条请求先取得若干页，预测 Q 恢复时的重算量">
    <label>R 在 Q 前面先取 {{k}} 页
      <input v-model.number="k" type="range" min="0" max="8"/>
    </label>
    <div class="controls">
      <button v-for="n in [0,1,4,7,8]" :key="n" type="button" :aria-pressed="k===n" @click="k=n">{{n}} 页</button>
    </div>
    <div class="dim">按 Q 的逻辑顺序，绿色可保留，橙色先被 R 取走</div>
    <div class="tiles">
      <span v-for="(n,j) in pages" :key="n" :class="j<8-k?'used':'evicted'">
        <b>页 {{n}}</b><small>{{j*16}}–{{j*16+15}}</small>
      </span>
    </div>
    <div class="pair wide-box" aria-live="polite">
      <div class="box"><b>可复用 {{remain}} 项</b><br>旧行重算 {{128-remain}} 项</div>
      <div class="box"><b>恢复输入 {{129-remain}} 行</b><br>包括位置 128 的新输入</div>
    </div>
    <figcaption>{{[1,4,7].includes(k)?'这个页数有 R 先进入的单卡记录。':k===0?'这相当于没有 R 先取页的对照。':'这是给定队列与次序的推算。'}} 假设旧键没有副本，R 独占新内容，两者之间没有其他分配。</figcaption>
  </figure>
</template>
