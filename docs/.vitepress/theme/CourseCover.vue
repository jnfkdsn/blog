<script setup lang="ts">
defineProps<{ slug: string }>()
</script>

<template>
  <div class="course-cover" :class="slug" aria-hidden="true">
    <svg viewBox="0 0 340 122" fill="none" stroke="currentColor" stroke-width="1.5"
         stroke-linecap="round" stroke-linejoin="round">
      <g opacity=".38" stroke-width="1">
        <path d="M24 24h8m-4-4v8m275 68h8m-4-4v8M311 24h-8m4-4v8M24 96h8m-4-4v8"/>
      </g>
      <g v-if="slug === 'traditional-compiler'">
        <path d="M170 22v10m0 4v5m0-6H112v12m58-12h56v12M112 60v13h-29v15m29-15h29v15m85-29v14h-29v15m29-15h29v15"/>
        <g v-for="([x,y,label],i) in [[170,21,'+'],[112,54,'×'],[226,54,'−'],[83,94,'a'],[141,94,'b'],[197,94,'c'],[255,94,'d']]" :key="i"
           :transform="'translate('+x+' '+y+')'">
          <rect x="-15" y="-9" width="34" height="23" rx="5" fill="currentColor" stroke-width="1"/>
          <rect x="-17" y="-11" width="34" height="23" rx="5" :fill="i===0?'currentColor':i<3?'var(--cover-mid)':'var(--cover-light)'"/>
          <text text-anchor="middle" y="6" :fill="i===0?'var(--cover-light)':'currentColor'"
                font-family="var(--vp-font-family-mono)" font-size="16" stroke="none" font-weight="600">{{ label }}</text>
        </g>
      </g>
      <g v-else-if="slug === 'mlir'">
        <path d="m49 50 113-40 127 45-113 40ZM49 70l113-40 127 45-113 40Z" stroke-dasharray="4 5" opacity=".6"/>
        <g v-for="i in [2,1,0]" :key="i" :transform="'translate(170 '+(35+i*24)+')'">
          <path d="M-80 0v6l80 28L80 6V0L0 28Z" fill="currentColor"/>
          <path d="M-80 0 0-28 80 0 0 28Z" :fill="i===0?'var(--cover-light)':'var(--cover-mid)'"/>
          <path d="m-80 0 80 28L80 0" stroke-width="1.2"/>
        </g>
        <g transform="matrix(1 .35 -1 .35 170 35)" fill="var(--cover-mid)" stroke-width="2">
          <rect x="-26" y="-26" width="22" height="22" rx="2"/>
          <rect x="4" y="-26" width="22" height="22" rx="2" fill="currentColor"/>
          <rect x="-26" y="4" width="22" height="22" rx="2"/>
          <rect x="4" y="4" width="22" height="22" rx="2"/>
        </g>
      </g>
      <g v-else-if="slug==='workloads'">
        <g transform="translate(15 0)">
          <g v-for="i in [0,1,2]" :key="i">
            <g v-for="j in [0,1,2,3]" :key="j">
              <path v-for="k in [0,1,2,3]" :key="k"
                    :d="'M'+(62+i*62)+' '+(31+j*21-(i===1||i===2?2:0))+'L'+(124+i*62)+' '+(31+k*21-(i===0||i===1?2:0))" stroke-width="1" opacity=".56"/>
            </g>
          </g>
          <g v-for="i in [0,1,2,3]" :key="i" :transform="'translate('+(62+i*62)+' '+(i===1||i===2?29:31)+')'">
            <g v-for="j in [0,1,2,3]" :key="j" :transform="'translate(0 '+(j*21)+')'">
              <circle r="7" cx="1" cy="2" fill="currentColor"/>
              <circle r="7" :fill="i===0||i===3?'var(--cover-light)':(i+j)%3===0?'currentColor':'var(--cover-mid)'"/>
            </g>
          </g>
        </g>
      </g>
      <g v-else>
        <path d="m146 33-32 28 32 28m48-56 32 28-32 28m-15-65-18 74" stroke-width="5"/>
      </g>
    </svg>
  </div>
</template>

<style>
.course-cover {
  --cover-light: #f4fffb;
  --cover-mid: #97decb;
  color: #126b60;
  background: #dff5ed;
  background-image: radial-gradient(color-mix(in srgb, currentColor 14%, transparent) .7px, transparent .95px);
  background-size: 12px 12px;
  background-position: center;
  display: grid;
  place-items: center;
}
.course-cover.mlir, .course-cover.programming-languages {
  color: #3559a0;
  --cover-mid: #a6c7fb;
  --cover-light: #f7fbff;
  background-color: #e5efff;
}
.course-cover.workloads {
  color: #a45823;
  --cover-mid: #f7b46d;
  --cover-light: #fffbf3;
  background-color: #fdf0db;
}
.course-cover svg { width: 94%; height: 82%; max-height: 112px; }
.dark .course-cover { background-color: #163f38; color: #5dbfae; --cover-mid: #318574; --cover-light: #e2fff7; }
.dark .course-cover.mlir, .dark .course-cover.programming-languages { background-color: #1c3049; color: #87b0fc; --cover-mid: #3968a5; --cover-light: #d9ebff; }
.dark .course-cover.workloads { background-color: #473320; color: #f2ac62; --cover-mid: #be723a; --cover-light: #ffeedc; }
.dark .course-cover text { fill: #112a28; }
</style>
