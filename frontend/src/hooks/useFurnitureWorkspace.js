import { useState } from 'react';

// A real reference image supplies depth and material cues that flat icons lack.
export const FURNITURE_PRESETS = [
  {
    id: 'preset_chair_1',
    name: 'Upholstered Dining Chair',
    category: 'chair',
    desc: 'TripoSR example; assumed height, replace with a measured value',
    height_m: 0.85,
    preview_url: '/samples/furniture/chair.png',
  },
];

// Owned by App so leaving a workspace disposes its viewport, not its result or
// pending generation. Large GLBs stay in memory; Save to library persists to disk.
export default function useFurnitureWorkspace() {
  const [furnitureImageBase64, setFurnitureImageBase64] = useState(FURNITURE_PRESETS[0].preview_url);
  const [furnitureName, setFurnitureName] = useState(FURNITURE_PRESETS[0].name);
  const [furnitureCategory, setFurnitureCategory] = useState(FURNITURE_PRESETS[0].category);
  const [removeBg, setRemoveBg] = useState(true);
  const [targetHeightM, setTargetHeightM] = useState(FURNITURE_PRESETS[0].height_m);
  const [isGenerating3D, setIsGenerating3D] = useState(false);
  const [generatedModel, setGeneratedModel] = useState(null);
  const [libraryType, setLibraryType] = useState('');
  const [saveSuccessMsg, setSaveSuccessMsg] = useState(null);
  const [wireframe3D, setWireframe3D] = useState(false);
  const [autoRotate3D, setAutoRotate3D] = useState(true);
  const [studioError, setStudioError] = useState(null);

  return {
    furnitureImageBase64, setFurnitureImageBase64, furnitureName, setFurnitureName,
    furnitureCategory, setFurnitureCategory, removeBg, setRemoveBg,
    targetHeightM, setTargetHeightM, isGenerating3D, setIsGenerating3D,
    generatedModel, setGeneratedModel, libraryType, setLibraryType,
    saveSuccessMsg, setSaveSuccessMsg, wireframe3D, setWireframe3D,
    autoRotate3D, setAutoRotate3D, studioError, setStudioError,
  };
}
