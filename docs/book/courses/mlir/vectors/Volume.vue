<script setup>
import { ref } from 'vue'
const h=ref(2),w=ref(3),d=ref(4)
function valid(i,t){return Math.floor(i/3)<h.value && i%3<w.value && t<d.value}

</script>

<template>
  <section class="bench" aria-label="沿归约轴切开乘积掩码">
    <div class="bar">
      <label>行 h = {{h}} <input type="range" v-model.number="h" min="1" max="2"></label>
      <label>列 w = {{w}} <input type="range" v-model.number="w" min="1" max="3"></label>
      <label>归约 d = {{d}} <input type="range" v-model.number="d" min="0" max="4"></label>
    </div>
    <div class="arrays">
      <div v-for="t in [0,1,2,3]" :key="t">
        t = {{t}}
        <div class="matrix" style="--n:3">
          <span v-for="p in 6" :key="p" :class="valid(p-1,t)?'hit':'off'">{{valid(p-1,t)?'×':'·'}}</span>
        </div>
      </div>
    </div>
    <div class="result" aria-live="polite">
      <template v-if="d">A 的 {{h*d}} 个值和 B 的 {{d*w}} 个值提供 {{h*w*d}} 项参与累加的乘积。每个有效输出加上 {{d}} 项。</template>
      <template v-else>取 K = 0。没有归约块需要执行，{{h*w}} 个有效输出都沿用初值。</template>
    </div>
    <small>四张表的行列都表示 u、v。× 表示参与累加，· 表示不贡献。</small>
  </section>
</template>

<style scoped>
@import './axes.css';
</style>
