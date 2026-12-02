/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      // 병실 화면(src/ward/ui.css)과 같은 색. 업로드·녹화·결과 화면이 같은 모양을 쓰도록 이름을 붙여 둔다.
      colors: {
        ward: {
          ink: '#172b45',
          muted: '#52647a',
          line: '#d7dfeb',
          blue: '#1e40af',
          blueDark: '#18358f',
          bg: '#f4f7fb',
          soft: '#edf2f8',
        },
      },
    },
  },
  plugins: [],
};
