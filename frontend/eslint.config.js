import js from '@eslint/js';
import globals from 'globals';
import react from 'eslint-plugin-react';
export default [{files:['**/*.{js,jsx}'],languageOptions:{ecmaVersion:'latest',sourceType:'module',parserOptions:{ecmaFeatures:{jsx:true}},globals:{...globals.browser}},plugins:{react},rules:{...js.configs.recommended.rules,'no-unused-vars':'off','react/jsx-uses-react':'error','react/jsx-uses-vars':'error'}}];
