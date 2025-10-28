
import React, { useState, useRef, useEffect, useCallback } from 'react';

// --- Helper Icon Components (defined outside App to prevent re-creation) ---

const UploadIcon: React.FC<{ className?: string }> = ({ className }) => (
  <svg className={className} xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor">
    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-8l-4-4m0 0L8 8m4-4v12" />
  </svg>
);

const DownloadIcon: React.FC<{ className?: string }> = ({ className }) => (
  <svg className={className} xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor">
    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-4l-4 4m0 0l-4-4m4 4V4" />
  </svg>
);

// --- UI Components (defined outside App) ---

interface ImageUploaderProps {
  onImageUpload: (event: React.ChangeEvent<HTMLInputElement>) => void;
}

const ImageUploader: React.FC<ImageUploaderProps> = ({ onImageUpload }) => (
  <div className="w-full">
    <label
      htmlFor="file-upload"
      className="relative cursor-pointer bg-gray-800 hover:bg-gray-700 text-indigo-400 font-semibold rounded-lg border-2 border-dashed border-gray-600 flex flex-col items-center justify-center p-6 transition-colors duration-300"
    >
      <UploadIcon className="w-10 h-10 mb-2" />
      <span>Upload Image</span>
      <span className="text-xs text-gray-400 mt-1">PNG, JPG, JPEG</span>
      <input id="file-upload" name="file-upload" type="file" className="sr-only" accept=".png,.jpg,.jpeg" onChange={onImageUpload} />
    </label>
  </div>
);

interface ImageDisplayProps {
  title: string;
  imageUrl: string | null;
  isLoading?: boolean;
}

const ImageDisplay: React.FC<ImageDisplayProps> = ({ title, imageUrl, isLoading = false }) => (
  <div className="bg-gray-800 p-4 rounded-lg shadow-lg w-full h-full flex flex-col">
    <h2 className="text-lg font-semibold text-gray-300 mb-4 text-center">{title}</h2>
    <div className="flex-grow flex items-center justify-center bg-black/30 rounded-md overflow-hidden min-h-[200px]">
      {isLoading ? (
        <div className="text-gray-400">Processing...</div>
      ) : imageUrl ? (
        <img src={imageUrl} alt={title} className="max-w-full max-h-full object-contain" />
      ) : (
        <div className="text-gray-500 text-center p-4">
            {title === "Original Image" ? "Upload an image to begin" : "Thresholded output will appear here"}
        </div>
      )}
    </div>
  </div>
);


// Thresholding method types
type ThresholdingMethod = 'binary' | 'binaryInv' | 'trunc' | 'tozero' | 'tozeroInv';

// Morphological operation types
type MorphologicalOperation = 'erosion' | 'dilation' | 'opening' | 'closing' | 
  'hitOrMiss' | 'boundaryExtraction' | 'regionFilling' | 'pruning' | 
  'topHat' | 'bottomHat' | 'morphologicalGradient';

// Segmentation types
type SegmentationType = 'semantic' | 'instance' | 'panoptic';

// Edge detection filter types
type EdgeFilterType = 'robert' | 'prewitt' | 'sobel';

const App: React.FC = () => {
  const [originalImageUrl, setOriginalImageUrl] = useState<string | null>(null);
  const [thresholdedImageUrl, setThresholdedImageUrl] = useState<string | null>(null);
  const [threshold, setThreshold] = useState<number>(127);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [fileName, setFileName] = useState<string>('thresholded-image.png');
  const [thresholdingMethod, setThresholdingMethod] = useState<ThresholdingMethod>('binary');
  const [morphologicalOperation, setMorphologicalOperation] = useState<MorphologicalOperation>('erosion');
  const [kernelSize, setKernelSize] = useState<number>(3);
  const [applyMorphology, setApplyMorphology] = useState<boolean>(false);
  
  // Segmentation states
  const [segmentationType, setSegmentationType] = useState<SegmentationType>('semantic');
  const [applySegmentation, setApplySegmentation] = useState<boolean>(false);
  const [segmentationResult, setSegmentationResult] = useState<string | null>(null);
  const [segmentationMask, setSegmentationMask] = useState<ImageData | null>(null);
  
  // Edge detection states
  const [edgeFilterType, setEdgeFilterType] = useState<EdgeFilterType>('sobel');
  const [applyEdgeDetection, setApplyEdgeDetection] = useState<boolean>(false);
  const [edgeDetectionResult, setEdgeDetectionResult] = useState<string | null>(null);
  const [edgeThreshold, setEdgeThreshold] = useState<number>(50);
  
  const grayscaleImageDataRef = useRef<ImageData | null>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const segmentationCanvasRef = useRef<HTMLCanvasElement>(null);
  const edgeDetectionCanvasRef = useRef<HTMLCanvasElement>(null);

  // Helper function to convert HSL to RGB
  const hslToRgb = useCallback((h: number, s: number, l: number) => {
    let r, g, b;
    
    if (s === 0) {
      r = g = b = l; // achromatic
    } else {
      const hue2rgb = (p: number, q: number, t: number) => {
        if (t < 0) t += 1;
        if (t > 1) t -= 1;
        if (t < 1/6) return p + (q - p) * 6 * t;
        if (t < 1/2) return q;
        if (t < 2/3) return p + (q - p) * (2/3 - t) * 6;
        return p;
      };
      
      const q = l < 0.5 ? l * (1 + s) : l + s - l * s;
      const p = 2 * l - q;
      r = hue2rgb(p, q, h + 1/3);
      g = hue2rgb(p, q, h);
      b = hue2rgb(p, q, h - 1/3);
    }
    
    return [Math.round(r * 255), Math.round(g * 255), Math.round(b * 255)];
  }, []);

  // Segmentation functions
  const performSegmentation = useCallback((imageData: ImageData, type: SegmentationType) => {
    const { width, height, data } = imageData;
    const result = new ImageData(new Uint8ClampedArray(data), width, height);
    
    switch (type) {
      case 'semantic': {
        // Semantic segmentation: group pixels by similar intensity ranges
        const result = new ImageData(new Uint8ClampedArray(data), width, height);
        const segments = new Map<number, number>(); // intensity -> segment id
        let segmentId = 1;
        
        for (let i = 0; i < data.length; i += 4) {
          const intensity = data[i];
          let segment = segments.get(intensity);
          
          if (!segment) {
            segment = segmentId++;
            segments.set(intensity, segment);
          }
          
          // Color each segment differently
          const hue = (segment * 137.5) % 360; // Golden angle for good distribution
          const rgb = hslToRgb(hue / 360, 0.7, 0.5);
          
          result.data[i] = rgb[0];     // red
          result.data[i + 1] = rgb[1]; // green
          result.data[i + 2] = rgb[2]; // blue
        }
        return result;
      }
      
      case 'instance': {
        // Instance segmentation: separate individual objects
        const result = new ImageData(new Uint8ClampedArray(data), width, height);
        const visited = new Set<number>();
        let instanceId = 1;
        
        const floodFill = (startX: number, startY: number, targetIntensity: number) => {
          const stack = [{ x: startX, y: startY }];
          const component: { x: number; y: number }[] = [];
          
          while (stack.length > 0) {
            const { x, y } = stack.pop()!;
            const key = y * width + x;
            
            if (x < 0 || x >= width || y < 0 || y >= height || visited.has(key)) continue;
            
            const pixelIndex = key * 4;
            const intensity = data[pixelIndex];
            
            if (Math.abs(intensity - targetIntensity) > 30) continue; // Similar intensity threshold
            
            visited.add(key);
            component.push({ x, y });
            
            // Add neighbors
            stack.push({ x: x + 1, y }, { x: x - 1, y }, { x, y: y + 1 }, { x, y: y - 1 });
          }
          
          return component;
        };
        
        for (let y = 0; y < height; y++) {
          for (let x = 0; x < width; x++) {
            const key = y * width + x;
            const pixelIndex = key * 4;
            
            if (!visited.has(key) && data[pixelIndex] > 50) { // Skip very dark pixels
              const component = floodFill(x, y, data[pixelIndex]);
              
              if (component.length > 100) { // Minimum component size
                const hue = (instanceId * 137.5) % 360;
                const rgb = hslToRgb(hue / 360, 0.8, 0.6);
                
                for (const { x: cx, y: cy } of component) {
                  const cIndex = (cy * width + cx) * 4;
                  result.data[cIndex] = rgb[0];
                  result.data[cIndex + 1] = rgb[1];
                  result.data[cIndex + 2] = rgb[2];
                }
                
                instanceId++;
              }
            }
          }
        }
        return result;
      }
      
      case 'panoptic': {
        // Panoptic segmentation: combines semantic and instance segmentation
        const result = new ImageData(new Uint8ClampedArray(data), width, height);
        const semanticMap = new Map<number, string>(); // intensity -> class
        const instanceMap = new Map<number, number>(); // pixel -> instance
        
        // First pass: semantic segmentation
        const intensityClasses = new Map<number, string>();
        const classes = ['background', 'foreground', 'object1', 'object2', 'object3'];
        
        for (let i = 0; i < data.length; i += 4) {
          const intensity = data[i];
          const classIndex = Math.floor(intensity / 51); // 0-4 classes
          intensityClasses.set(intensity, classes[classIndex] || 'unknown');
        }
        
        // Second pass: instance segmentation within semantic classes
        const visited = new Set<number>();
        let instanceId = 1;
        
        for (let y = 0; y < height; y++) {
          for (let x = 0; x < width; x++) {
            const key = y * width + x;
            const pixelIndex = key * 4;
            
            if (!visited.has(key) && data[pixelIndex] > 50) {
              const intensity = data[pixelIndex];
              const semanticClass = intensityClasses.get(intensity) || 'unknown';
              
              // Flood fill for this instance
              const stack = [{ x, y }];
              const component: { x: number; y: number }[] = [];
              
              while (stack.length > 0) {
                const { x: sx, y: sy } = stack.pop()!;
                const sKey = sy * width + sx;
                
                if (sx < 0 || sx >= width || sy < 0 || sy >= height || visited.has(sKey)) continue;
                
                const sPixelIndex = sKey * 4;
                const sIntensity = data[sPixelIndex];
                
                if (Math.abs(sIntensity - intensity) > 30) continue;
                
                visited.add(sKey);
                component.push({ x: sx, y: sy });
                
                stack.push({ x: sx + 1, y: sy }, { x: sx - 1, y: sy }, { x: sx, y: sy + 1 }, { x: sx, y: sy - 1 });
              }
              
              if (component.length > 50) { // Minimum instance size
                // Color based on semantic class and instance
                const classHue = classes.indexOf(semanticClass) * 60;
                const instanceHue = (instanceId * 20) % 60;
                const hue = (classHue + instanceHue) % 360;
                const rgb = hslToRgb(hue / 360, 0.7, 0.5);
                
                for (const { x: cx, y: cy } of component) {
                  const cIndex = (cy * width + cx) * 4;
                  result.data[cIndex] = rgb[0];
                  result.data[cIndex + 1] = rgb[1];
                  result.data[cIndex + 2] = rgb[2];
                }
                
                instanceId++;
              }
            }
          }
        }
        return result;
      }
      
      default:
        return new ImageData(new Uint8ClampedArray(data), width, height);
    }
  }, [hslToRgb]);

  // Edge detection functions
  const performEdgeDetection = useCallback((imageData: ImageData, filterType: EdgeFilterType, threshold: number) => {
    const { width, height, data } = imageData;
    const result = new ImageData(new Uint8ClampedArray(data), width, height);
    
    // Helper function to get pixel value safely
    const getPixel = (x: number, y: number): number => {
      if (x < 0 || x >= width || y < 0 || y >= height) return 0;
      const index = (y * width + x) * 4;
      return data[index]; // Grayscale value
    };
    
    // Helper function to set pixel value
    const setPixel = (x: number, y: number, value: number) => {
      if (x < 0 || x >= width || y < 0 || y >= height) return;
      const index = (y * width + x) * 4;
      result.data[index] = value;
      result.data[index + 1] = value;
      result.data[index + 2] = value;
    };
    
    switch (filterType) {
      case 'robert': {
        // Robert Cross operator
        // Gx = [1, 0; 0, -1], Gy = [0, 1; -1, 0]
        for (let y = 0; y < height - 1; y++) {
          for (let x = 0; x < width - 1; x++) {
            const gx = getPixel(x, y) - getPixel(x + 1, y + 1);
            const gy = getPixel(x + 1, y) - getPixel(x, y + 1);
            const magnitude = Math.sqrt(gx * gx + gy * gy);
            const edgeValue = magnitude > threshold ? 255 : 0;
            setPixel(x, y, edgeValue);
          }
        }
        break;
      }
      
      case 'prewitt': {
        // Prewitt operator
        // Gx = [-1, 0, 1; -1, 0, 1; -1, 0, 1], Gy = [-1, -1, -1; 0, 0, 0; 1, 1, 1]
        for (let y = 1; y < height - 1; y++) {
          for (let x = 1; x < width - 1; x++) {
            const gx = 
              -getPixel(x - 1, y - 1) + getPixel(x + 1, y - 1) +
              -getPixel(x - 1, y) + getPixel(x + 1, y) +
              -getPixel(x - 1, y + 1) + getPixel(x + 1, y + 1);
            
            const gy = 
              -getPixel(x - 1, y - 1) - getPixel(x, y - 1) - getPixel(x + 1, y - 1) +
              getPixel(x - 1, y + 1) + getPixel(x, y + 1) + getPixel(x + 1, y + 1);
            
            const magnitude = Math.sqrt(gx * gx + gy * gy);
            const edgeValue = magnitude > threshold ? 255 : 0;
            setPixel(x, y, edgeValue);
          }
        }
        break;
      }
      
      case 'sobel': {
        // Sobel operator
        // Gx = [-1, 0, 1; -2, 0, 2; -1, 0, 1], Gy = [-1, -2, -1; 0, 0, 0; 1, 2, 1]
        for (let y = 1; y < height - 1; y++) {
          for (let x = 1; x < width - 1; x++) {
            const gx = 
              -getPixel(x - 1, y - 1) + getPixel(x + 1, y - 1) +
              -2 * getPixel(x - 1, y) + 2 * getPixel(x + 1, y) +
              -getPixel(x - 1, y + 1) + getPixel(x + 1, y + 1);
            
            const gy = 
              -getPixel(x - 1, y - 1) - 2 * getPixel(x, y - 1) - getPixel(x + 1, y - 1) +
              getPixel(x - 1, y + 1) + 2 * getPixel(x, y + 1) + getPixel(x + 1, y + 1);
            
            const magnitude = Math.sqrt(gx * gx + gy * gy);
            const edgeValue = magnitude > threshold ? 255 : 0;
            setPixel(x, y, edgeValue);
          }
        }
        break;
      }
    }
    
    return result;
  }, []);

  const processImage = useCallback((imageUrl: string) => {
    setIsLoading(true);
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d', { willReadFrequently: true });
    if (!canvas || !ctx) {
        setIsLoading(false);
        return;
    };

    const img = new Image();
    img.crossOrigin = "Anonymous";
    img.src = imageUrl;
    img.onload = () => {
      canvas.width = img.width;
      canvas.height = img.height;
      ctx.drawImage(img, 0, 0);
      const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
      const data = imageData.data;
      
      // Convert to grayscale
      for (let i = 0; i < data.length; i += 4) {
        const avg = data[i] * 0.299 + data[i + 1] * 0.587 + data[i + 2] * 0.114;
        data[i] = avg; // red
        data[i + 1] = avg; // green
        data[i + 2] = avg; // blue
      }
      grayscaleImageDataRef.current = imageData;
      applyThreshold(imageData, threshold, thresholdingMethod);
      setIsLoading(false);
    };
    img.onerror = () => {
        setIsLoading(false);
        console.error("Failed to load image.");
    };
  }, [threshold]);


  const applyThreshold = useCallback((grayscaleData: ImageData, thresholdValue: number, method: ThresholdingMethod) => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d');
    if (!canvas || !ctx) return;
    
    // Create a new ImageData object to avoid modifying the original grayscale data
    const thresholdedData = new ImageData(
      new Uint8ClampedArray(grayscaleData.data),
      grayscaleData.width,
      grayscaleData.height
    );

    const data = thresholdedData.data;
    for (let i = 0; i < data.length; i += 4) {
        const pixelValue = data[i]; // Grayscale value
        let newValue: number;
        
        switch (method) {
          case 'binary':
            // THRESH_BINARY: dst(x,y) = maxval if src(x,y) > thresh, else 0
            newValue = pixelValue > thresholdValue ? 255 : 0;
            break;
          case 'binaryInv':
            // THRESH_BINARY_INV: dst(x,y) = 0 if src(x,y) > thresh, else maxval
            newValue = pixelValue > thresholdValue ? 0 : 255;
            break;
          case 'trunc':
            // THRESH_TRUNC: dst(x,y) = threshold if src(x,y) > thresh, else src(x,y)
            newValue = pixelValue > thresholdValue ? thresholdValue : pixelValue;
            break;
          case 'tozero':
            // THRESH_TOZERO: dst(x,y) = src(x,y) if src(x,y) > thresh, else 0
            newValue = pixelValue > thresholdValue ? pixelValue : 0;
            break;
          case 'tozeroInv':
            // THRESH_TOZERO_INV: dst(x,y) = 0 if src(x,y) > thresh, else src(x,y)
            newValue = pixelValue > thresholdValue ? 0 : pixelValue;
            break;
          default:
            newValue = pixelValue > thresholdValue ? 255 : 0;
        }
        
        data[i] = newValue;     // red
        data[i + 1] = newValue; // green
        data[i + 2] = newValue; // blue
    }
    ctx.putImageData(thresholdedData, 0, 0);
    
    // Apply morphological operations if enabled
    if (applyMorphology) {
      const morphedData = applyMorphologicalOperation(thresholdedData, morphologicalOperation, kernelSize);
      ctx.putImageData(morphedData, 0, 0);
    }
    
    setThresholdedImageUrl(canvas.toDataURL('image/png'));
    
    // Apply segmentation if enabled
    if (applySegmentation) {
      const segCanvas = segmentationCanvasRef.current;
      const segCtx = segCanvas?.getContext('2d');
      if (segCanvas && segCtx) {
        segCanvas.width = canvas.width;
        segCanvas.height = canvas.height;
        segCtx.drawImage(canvas, 0, 0);
        const segImageData = segCtx.getImageData(0, 0, segCanvas.width, segCanvas.height);
        
        // Convert to grayscale for segmentation
        const segData = segImageData.data;
        for (let i = 0; i < segData.length; i += 4) {
          const avg = segData[i] * 0.299 + segData[i + 1] * 0.587 + segData[i + 2] * 0.114;
          segData[i] = avg;
          segData[i + 1] = avg;
          segData[i + 2] = avg;
        }
        
        const segmentedData = performSegmentation(segImageData, segmentationType);
        segCtx.putImageData(segmentedData, 0, 0);
        setSegmentationResult(segCanvas.toDataURL('image/png'));
        setSegmentationMask(segmentedData);
      }
    } else {
      setSegmentationResult(null);
      setSegmentationMask(null);
    }
    
    // Apply edge detection if enabled
    if (applyEdgeDetection) {
      const edgeCanvas = edgeDetectionCanvasRef.current;
      const edgeCtx = edgeCanvas?.getContext('2d');
      if (edgeCanvas && edgeCtx) {
        edgeCanvas.width = canvas.width;
        edgeCanvas.height = canvas.height;
        edgeCtx.drawImage(canvas, 0, 0);
        const edgeImageData = edgeCtx.getImageData(0, 0, edgeCanvas.width, edgeCanvas.height);
        
        // Convert to grayscale for edge detection
        const edgeData = edgeImageData.data;
        for (let i = 0; i < edgeData.length; i += 4) {
          const avg = edgeData[i] * 0.299 + edgeData[i + 1] * 0.587 + edgeData[i + 2] * 0.114;
          edgeData[i] = avg;
          edgeData[i + 1] = avg;
          edgeData[i + 2] = avg;
        }
        
        const edgeDetectedData = performEdgeDetection(edgeImageData, edgeFilterType, edgeThreshold);
        edgeCtx.putImageData(edgeDetectedData, 0, 0);
        setEdgeDetectionResult(edgeCanvas.toDataURL('image/png'));
      }
    } else {
      setEdgeDetectionResult(null);
    }
  }, [applyMorphology, morphologicalOperation, kernelSize, applySegmentation, segmentationType, performSegmentation, applyEdgeDetection, edgeFilterType, edgeThreshold, performEdgeDetection]);

  // Helper functions for morphological operations
  const applyErosion = useCallback((data: Uint8ClampedArray, width: number, height: number, kernelSize: number) => {
    const result = new Uint8ClampedArray(data);
    const halfKernel = Math.floor(kernelSize / 2);
    
    for (let y = halfKernel; y < height - halfKernel; y++) {
      for (let x = halfKernel; x < width - halfKernel; x++) {
        const pixelIndex = (y * width + x) * 4;
        let minValue = 255;
        
        for (let ky = -halfKernel; ky <= halfKernel; ky++) {
          for (let kx = -halfKernel; kx <= halfKernel; kx++) {
            const neighborIndex = ((y + ky) * width + (x + kx)) * 4;
            minValue = Math.min(minValue, data[neighborIndex]);
          }
        }
        
        result[pixelIndex] = minValue;
        result[pixelIndex + 1] = minValue;
        result[pixelIndex + 2] = minValue;
      }
    }
    return result;
  }, []);

  const applyDilation = useCallback((data: Uint8ClampedArray, width: number, height: number, kernelSize: number) => {
    const result = new Uint8ClampedArray(data);
    const halfKernel = Math.floor(kernelSize / 2);
    
    for (let y = halfKernel; y < height - halfKernel; y++) {
      for (let x = halfKernel; x < width - halfKernel; x++) {
        const pixelIndex = (y * width + x) * 4;
        let maxValue = 0;
        
        for (let ky = -halfKernel; ky <= halfKernel; ky++) {
          for (let kx = -halfKernel; kx <= halfKernel; kx++) {
            const neighborIndex = ((y + ky) * width + (x + kx)) * 4;
            maxValue = Math.max(maxValue, data[neighborIndex]);
          }
        }
        
        result[pixelIndex] = maxValue;
        result[pixelIndex + 1] = maxValue;
        result[pixelIndex + 2] = maxValue;
      }
    }
    return result;
  }, []);

  // Morphological operations functions
  const applyMorphologicalOperation = useCallback((imageData: ImageData, operation: MorphologicalOperation, kernelSize: number) => {
    const { width, height, data } = imageData;
    let result: ImageData;
    
    switch (operation) {
      case 'erosion':
        result = new ImageData(applyErosion(data, width, height, kernelSize), width, height);
        break;
        
      case 'dilation':
        result = new ImageData(applyDilation(data, width, height, kernelSize), width, height);
        break;
        
      case 'opening': {
        // Opening = erosion followed by dilation
        const eroded = applyErosion(data, width, height, kernelSize);
        const opened = applyDilation(eroded, width, height, kernelSize);
        result = new ImageData(opened, width, height);
        break;
      }
      
      case 'closing': {
        // Closing = dilation followed by erosion
        const dilated = applyDilation(data, width, height, kernelSize);
        const closed = applyErosion(dilated, width, height, kernelSize);
        result = new ImageData(closed, width, height);
        break;
      }
      
      case 'hitOrMiss': {
        // Hit-or-Miss Transform: finds specific patterns
        const result = new ImageData(new Uint8ClampedArray(data), width, height);
        const halfKernel = Math.floor(kernelSize / 2);
        
        for (let y = halfKernel; y < height - halfKernel; y++) {
          for (let x = halfKernel; x < width - halfKernel; x++) {
            const pixelIndex = (y * width + x) * 4;
            let hit = true;
            
            // Simple hit-or-miss pattern: center pixel white, corners black
            const centerValue = data[pixelIndex];
            if (centerValue < 128) hit = false; // Center should be white
            
            if (hit) {
              // Check corner pattern
              const corners = [
                data[((y - halfKernel) * width + (x - halfKernel)) * 4], // top-left
                data[((y - halfKernel) * width + (x + halfKernel)) * 4], // top-right
                data[((y + halfKernel) * width + (x - halfKernel)) * 4], // bottom-left
                data[((y + halfKernel) * width + (x + halfKernel)) * 4]  // bottom-right
              ];
              
              for (const corner of corners) {
                if (corner > 128) { // Corners should be black
                  hit = false;
                  break;
                }
              }
            }
            
            const value = hit ? 255 : 0;
            result.data[pixelIndex] = value;
            result.data[pixelIndex + 1] = value;
            result.data[pixelIndex + 2] = value;
          }
        }
        return result;
      }
      
      case 'boundaryExtraction': {
        // Boundary = Original - Erosion
        const eroded = applyErosion(data, width, height, kernelSize);
        const result = new ImageData(new Uint8ClampedArray(data), width, height);
        
        for (let i = 0; i < data.length; i += 4) {
          const original = data[i];
          const erodedVal = eroded[i];
          const boundary = Math.abs(original - erodedVal);
          
          result.data[i] = boundary;
          result.data[i + 1] = boundary;
          result.data[i + 2] = boundary;
        }
        return result;
      }
      
      case 'regionFilling': {
        // Simplified region filling: flood fill from borders
        const result = new ImageData(new Uint8ClampedArray(data), width, height);
        const visited = new Set<number>();
        
        const floodFill = (startX: number, startY: number) => {
          const stack = [{ x: startX, y: startY }];
          
          while (stack.length > 0) {
            const { x, y } = stack.pop()!;
            const key = y * width + x;
            
            if (x < 0 || x >= width || y < 0 || y >= height || visited.has(key)) continue;
            
            const pixelIndex = key * 4;
            if (data[pixelIndex] < 128) continue; // Skip white pixels
            
            visited.add(key);
            result.data[pixelIndex] = 255;
            result.data[pixelIndex + 1] = 255;
            result.data[pixelIndex + 2] = 255;
            
            // Add neighbors
            stack.push({ x: x + 1, y }, { x: x - 1, y }, { x, y: y + 1 }, { x, y: y - 1 });
          }
        };
        
        // Fill from borders
        for (let x = 0; x < width; x++) {
          floodFill(x, 0);
          floodFill(x, height - 1);
        }
        for (let y = 0; y < height; y++) {
          floodFill(0, y);
          floodFill(width - 1, y);
        }
        
        return result;
      }
      
      case 'pruning': {
        // Pruning: removes thin lines and small objects
        const result = new ImageData(new Uint8ClampedArray(data), width, height);
        const halfKernel = Math.floor(kernelSize / 2);
        
        for (let y = halfKernel; y < height - halfKernel; y++) {
          for (let x = halfKernel; x < width - halfKernel; x++) {
            const pixelIndex = (y * width + x) * 4;
            const centerValue = data[pixelIndex];
            
            if (centerValue > 128) { // White pixel
              let neighbors = 0;
              // Count 8-connected neighbors
              for (let ky = -1; ky <= 1; ky++) {
                for (let kx = -1; kx <= 1; kx++) {
                  if (ky === 0 && kx === 0) continue;
                  const neighborIndex = ((y + ky) * width + (x + kx)) * 4;
                  if (data[neighborIndex] > 128) neighbors++;
                }
              }
              
              // Keep pixel if it has enough neighbors (not isolated)
              const value = neighbors >= 2 ? 255 : 0;
              result.data[pixelIndex] = value;
              result.data[pixelIndex + 1] = value;
              result.data[pixelIndex + 2] = value;
            } else {
              result.data[pixelIndex] = centerValue;
              result.data[pixelIndex + 1] = centerValue;
              result.data[pixelIndex + 2] = centerValue;
            }
          }
        }
        return result;
      }
      
      case 'topHat': {
        // Top Hat = Original - Opening
        const eroded = applyErosion(data, width, height, kernelSize);
        const opened = applyDilation(eroded, width, height, kernelSize);
        const result = new ImageData(new Uint8ClampedArray(data), width, height);
        
        for (let i = 0; i < data.length; i += 4) {
          const original = data[i];
          const openedVal = opened[i];
          const topHat = Math.max(0, original - openedVal);
          
          result.data[i] = topHat;
          result.data[i + 1] = topHat;
          result.data[i + 2] = topHat;
        }
        return result;
      }
      
      case 'bottomHat': {
        // Bottom Hat = Closing - Original
        const dilated = applyDilation(data, width, height, kernelSize);
        const closed = applyErosion(dilated, width, height, kernelSize);
        const result = new ImageData(new Uint8ClampedArray(data), width, height);
        
        for (let i = 0; i < data.length; i += 4) {
          const original = data[i];
          const closedVal = closed[i];
          const bottomHat = Math.max(0, closedVal - original);
          
          result.data[i] = bottomHat;
          result.data[i + 1] = bottomHat;
          result.data[i + 2] = bottomHat;
        }
        return result;
      }
      
      case 'morphologicalGradient': {
        // Morphological Gradient = Dilation - Erosion
        const dilated = applyDilation(data, width, height, kernelSize);
        const eroded = applyErosion(data, width, height, kernelSize);
        const result = new ImageData(new Uint8ClampedArray(data), width, height);
        
        for (let i = 0; i < data.length; i += 4) {
          const dilatedVal = dilated[i];
          const erodedVal = eroded[i];
          const gradient = dilatedVal - erodedVal;
          
          result.data[i] = gradient;
          result.data[i + 1] = gradient;
          result.data[i + 2] = gradient;
        }
        return result;
      }
      
      default:
        result = new ImageData(new Uint8ClampedArray(data), width, height);
    }
    
    return result;
  }, [applyErosion, applyDilation]);


  useEffect(() => {
    if (originalImageUrl) {
      processImage(originalImageUrl);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [originalImageUrl]);
  
  useEffect(() => {
    if (grayscaleImageDataRef.current) {
      applyThreshold(grayscaleImageDataRef.current, threshold, thresholdingMethod);
    }
  }, [threshold, thresholdingMethod, applyThreshold, applyMorphology, morphologicalOperation, kernelSize]);

  // Update filename when threshold or method changes
  useEffect(() => {
    if (originalImageUrl && fileName.includes('-')) {
      const parts = fileName.split('-');
      if (parts.length >= 3) {
        const baseName = parts[0];
        const extension = parts[parts.length - 1];
        let newFileName = `${baseName}-${thresholdingMethod}-${threshold}`;
        if (applyMorphology) {
          newFileName += `-${morphologicalOperation}-${kernelSize}`;
        }
        setFileName(`${newFileName}.${extension}`);
      }
    }
  }, [threshold, thresholdingMethod, originalImageUrl, applyMorphology, morphologicalOperation, kernelSize]);

  const handleImageUpload = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (file) {
      const baseName = file.name.split('.')[0];
      const extension = file.name.split('.').pop();
      let newFileName = `${baseName}-${thresholdingMethod}-${threshold}`;
      if (applyMorphology) {
        newFileName += `-${morphologicalOperation}-${kernelSize}`;
      }
      setFileName(`${newFileName}.${extension}`);
      const reader = new FileReader();
      reader.onloadend = () => {
        setOriginalImageUrl(reader.result as string);
      };
      reader.readAsDataURL(file);
    }
  };

  const handleDownload = () => {
    if (!thresholdedImageUrl) return;
    const link = document.createElement('a');
    link.href = thresholdedImageUrl;
    link.download = fileName;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const handleSegmentationDownload = () => {
    if (!segmentationResult) return;
    const link = document.createElement('a');
    link.href = segmentationResult;
    const segFileName = fileName.replace('.', `-segmentation-${segmentationType}.`);
    link.download = segFileName;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const handleEdgeDetectionDownload = () => {
    if (!edgeDetectionResult) return;
    const link = document.createElement('a');
    link.href = edgeDetectionResult;
    const edgeFileName = fileName.replace('.', `-edge-${edgeFilterType}-${edgeThreshold}.`);
    link.download = edgeFileName;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  return (
    <div className="min-h-screen bg-gray-900 text-white font-sans p-4 sm:p-6 md:p-8">
      <canvas ref={canvasRef} className="hidden" />
      <canvas ref={segmentationCanvasRef} className="hidden" />
      <canvas ref={edgeDetectionCanvasRef} className="hidden" />
      <header className="text-center mb-8">
        <h1 className="text-4xl sm:text-5xl font-bold text-transparent bg-clip-text bg-gradient-to-r from-indigo-400 to-purple-500">
          Image Thresholding Tool
        </h1>
        <p className="text-gray-400 mt-2">Complete computer vision toolkit with thresholding, morphological operations, segmentation, and edge detection.</p>
      </header>

      <main className="grid grid-cols-1 lg:grid-cols-3 gap-8 max-w-7xl mx-auto">
        {/* Controls Column */}
        <div className="lg:col-span-1 bg-gray-800/50 p-6 rounded-xl shadow-2xl border border-gray-700 flex flex-col gap-8">
          <ImageUploader onImageUpload={handleImageUpload} />

          <div className="w-full">
            <label htmlFor="threshold-method" className="block mb-2 font-medium text-gray-300">
              Thresholding Method
            </label>
            <select
              id="threshold-method"
              value={thresholdingMethod}
              onChange={(e) => setThresholdingMethod(e.target.value as ThresholdingMethod)}
              className="w-full p-3 bg-gray-700 border border-gray-600 rounded-lg text-white focus:outline-none focus:ring-2 focus:ring-indigo-500 focus:border-transparent"
              disabled={!originalImageUrl}
            >
              <option value="binary">Binary (THRESH_BINARY)</option>
              <option value="binaryInv">Binary Inverted (THRESH_BINARY_INV)</option>
              <option value="trunc">Truncated (THRESH_TRUNC)</option>
              <option value="tozero">To Zero (THRESH_TOZERO)</option>
              <option value="tozeroInv">To Zero Inverted (THRESH_TOZERO_INV)</option>
            </select>
          </div>

          <div className="w-full">
            <label htmlFor="threshold-slider" className="block mb-2 font-medium text-gray-300">
              Threshold Value: <span className="font-bold text-indigo-400">{threshold}</span>
            </label>
            <input
              id="threshold-slider"
              type="range"
              min="0"
              max="255"
              value={threshold}
              onChange={(e) => setThreshold(Number(e.target.value))}
              className="w-full h-2 bg-gray-700 rounded-lg appearance-none cursor-pointer"
              disabled={!originalImageUrl}
            />
            <div className="flex justify-between text-xs text-gray-400 mt-1">
              <span>0</span>
              <span>127</span>
              <span>255</span>
            </div>
          </div>

          {/* Morphological Operations Section */}
          <div className="w-full border-t border-gray-600 pt-6">
            <h3 className="text-lg font-semibold text-gray-300 mb-4">Morphological Operations</h3>
            
            <div className="w-full mb-4">
              <label className="flex items-center">
                <input
                  type="checkbox"
                  checked={applyMorphology}
                  onChange={(e) => setApplyMorphology(e.target.checked)}
                  className="mr-3 h-4 w-4 text-indigo-600 focus:ring-indigo-500 border-gray-300 rounded"
                  disabled={!originalImageUrl}
                />
                <span className="text-gray-300 font-medium">Enable Morphological Operations</span>
              </label>
            </div>

            {applyMorphology && (
              <>
                <div className="w-full mb-4">
                  <label htmlFor="morph-operation" className="block mb-2 font-medium text-gray-300">
                    Operation
                  </label>
                  <select
                    id="morph-operation"
                    value={morphologicalOperation}
                    onChange={(e) => setMorphologicalOperation(e.target.value as MorphologicalOperation)}
                    className="w-full p-3 bg-gray-700 border border-gray-600 rounded-lg text-white focus:outline-none focus:ring-2 focus:ring-indigo-500 focus:border-transparent"
                  >
                    <optgroup label="Basic Operations">
                      <option value="erosion">Erosion</option>
                      <option value="dilation">Dilation</option>
                      <option value="opening">Opening (Erosion + Dilation)</option>
                      <option value="closing">Closing (Dilation + Erosion)</option>
                    </optgroup>
                    <optgroup label="Advanced Operations">
                      <option value="hitOrMiss">Hit or Miss Transform</option>
                      <option value="boundaryExtraction">Boundary Extraction</option>
                      <option value="regionFilling">Region Filling</option>
                      <option value="pruning">Pruning</option>
                      <option value="topHat">Top Hat Transform</option>
                      <option value="bottomHat">Bottom Hat Transform</option>
                      <option value="morphologicalGradient">Morphological Gradient</option>
                    </optgroup>
                  </select>
                </div>

                <div className="w-full">
                  <label htmlFor="kernel-size" className="block mb-2 font-medium text-gray-300">
                    Kernel Size: <span className="font-bold text-indigo-400">{kernelSize}x{kernelSize}</span>
                  </label>
                  <input
                    id="kernel-size"
                    type="range"
                    min="3"
                    max="15"
                    step="2"
                    value={kernelSize}
                    onChange={(e) => setKernelSize(Number(e.target.value))}
                    className="w-full h-2 bg-gray-700 rounded-lg appearance-none cursor-pointer"
                  />
                  <div className="flex justify-between text-xs text-gray-400 mt-1">
                    <span>3x3</span>
                    <span>9x9</span>
                    <span>15x15</span>
                  </div>
                </div>
              </>
            )}
          </div>

          {/* Segmentation Section */}
          <div className="w-full border-t border-gray-600 pt-6">
            <h3 className="text-lg font-semibold text-gray-300 mb-4">Image Segmentation</h3>
            
            <div className="w-full mb-4">
              <label className="flex items-center">
                <input
                  type="checkbox"
                  checked={applySegmentation}
                  onChange={(e) => setApplySegmentation(e.target.checked)}
                  className="mr-3 h-4 w-4 text-indigo-600 focus:ring-indigo-500 border-gray-300 rounded"
                  disabled={!originalImageUrl}
                />
                <span className="text-gray-300 font-medium">Enable Image Segmentation</span>
              </label>
            </div>

            {applySegmentation && (
              <div className="w-full">
                <label htmlFor="segmentation-type" className="block mb-2 font-medium text-gray-300">
                  Segmentation Type
                </label>
                <select
                  id="segmentation-type"
                  value={segmentationType}
                  onChange={(e) => setSegmentationType(e.target.value as SegmentationType)}
                  className="w-full p-3 bg-gray-700 border border-gray-600 rounded-lg text-white focus:outline-none focus:ring-2 focus:ring-indigo-500 focus:border-transparent"
                >
                  <option value="semantic">Semantic Segmentation</option>
                  <option value="instance">Instance Segmentation</option>
                  <option value="panoptic">Panoptic Segmentation</option>
                </select>
                <div className="mt-2 text-xs text-gray-400">
                  {segmentationType === 'semantic' && 'Groups pixels by similar characteristics'}
                  {segmentationType === 'instance' && 'Separates individual objects'}
                  {segmentationType === 'panoptic' && 'Combines semantic and instance segmentation'}
                </div>
              </div>
            )}
          </div>

          {/* Edge Detection Section */}
          <div className="w-full border-t border-gray-600 pt-6">
            <h3 className="text-lg font-semibold text-gray-300 mb-4">Edge Detection</h3>
            
            <div className="w-full mb-4">
              <label className="flex items-center">
                <input
                  type="checkbox"
                  checked={applyEdgeDetection}
                  onChange={(e) => setApplyEdgeDetection(e.target.checked)}
                  className="mr-3 h-4 w-4 text-indigo-600 focus:ring-indigo-500 border-gray-300 rounded"
                  disabled={!originalImageUrl}
                />
                <span className="text-gray-300 font-medium">Enable Edge Detection</span>
              </label>
            </div>

            {applyEdgeDetection && (
              <>
                <div className="w-full mb-4">
                  <label htmlFor="edge-filter-type" className="block mb-2 font-medium text-gray-300">
                    Edge Detection Filter
                  </label>
                  <select
                    id="edge-filter-type"
                    value={edgeFilterType}
                    onChange={(e) => setEdgeFilterType(e.target.value as EdgeFilterType)}
                    className="w-full p-3 bg-gray-700 border border-gray-600 rounded-lg text-white focus:outline-none focus:ring-2 focus:ring-indigo-500 focus:border-transparent"
                  >
                    <option value="robert">Robert Cross Filter</option>
                    <option value="prewitt">Prew Detection Filter</option>
                    <option value="sobel">Sobel Filter</option>
                  </select>
                  <div className="mt-2 text-xs text-gray-400">
                    {edgeFilterType === 'robert' && 'Simple 2x2 gradient operator for basic edge detection'}
                    {edgeFilterType === 'prewitt' && '3x3 gradient operator with good noise resistance'}
                    {edgeFilterType === 'sobel' && 'Enhanced 3x3 gradient operator with better edge detection'}
                  </div>
                </div>

                <div className="w-full">
                  <label htmlFor="edge-threshold" className="block mb-2 font-medium text-gray-300">
                    Edge Threshold: <span className="font-bold text-indigo-400">{edgeThreshold}</span>
                  </label>
                  <input
                    id="edge-threshold"
                    type="range"
                    min="10"
                    max="200"
                    value={edgeThreshold}
                    onChange={(e) => setEdgeThreshold(Number(e.target.value))}
                    className="w-full h-2 bg-gray-700 rounded-lg appearance-none cursor-pointer"
                  />
                  <div className="flex justify-between text-xs text-gray-400 mt-1">
                    <span>10 (More edges)</span>
                    <span>100</span>
                    <span>200 (Fewer edges)</span>
                  </div>
                </div>
              </>
            )}
          </div>

          <div className="flex flex-col gap-3">
            <button
              onClick={handleDownload}
              disabled={!thresholdedImageUrl}
              className="w-full flex items-center justify-center gap-2 bg-indigo-600 hover:bg-indigo-700 disabled:bg-gray-600 disabled:cursor-not-allowed text-white font-bold py-3 px-4 rounded-lg transition-colors duration-300 focus:outline-none focus:ring-2 focus:ring-offset-2 focus:ring-offset-gray-900 focus:ring-indigo-500"
            >
              <DownloadIcon className="w-5 h-5" />
              Save Processed Image
            </button>
            
            {applySegmentation && segmentationResult && (
              <button
                onClick={handleSegmentationDownload}
                className="w-full flex items-center justify-center gap-2 bg-purple-600 hover:bg-purple-700 text-white font-bold py-3 px-4 rounded-lg transition-colors duration-300 focus:outline-none focus:ring-2 focus:ring-offset-2 focus:ring-offset-gray-900 focus:ring-purple-500"
              >
                <DownloadIcon className="w-5 h-5" />
                Save Segmentation
              </button>
            )}
            
            {applyEdgeDetection && edgeDetectionResult && (
              <button
                onClick={handleEdgeDetectionDownload}
                className="w-full flex items-center justify-center gap-2 bg-green-600 hover:bg-green-700 text-white font-bold py-3 px-4 rounded-lg transition-colors duration-300 focus:outline-none focus:ring-2 focus:ring-offset-2 focus:ring-offset-gray-900 focus:ring-green-500"
              >
                <DownloadIcon className="w-5 h-5" />
                Save Edge Detection
              </button>
            )}
          </div>
        </div>

        {/* Images Column */}
        <div className="lg:col-span-2 grid grid-cols-1 md:grid-cols-2 gap-8">
          <ImageDisplay title="Original Image" imageUrl={originalImageUrl} />
          <ImageDisplay title="Thresholded Image Output" imageUrl={thresholdedImageUrl} isLoading={isLoading} />
          {applySegmentation && segmentationResult && (
            <ImageDisplay 
              title={`${segmentationType.charAt(0).toUpperCase() + segmentationType.slice(1)} Segmentation`} 
              imageUrl={segmentationResult} 
            />
          )}
          {applyEdgeDetection && edgeDetectionResult && (
            <ImageDisplay 
              title={`${edgeFilterType.charAt(0).toUpperCase() + edgeFilterType.slice(1)} Edge Detection`} 
              imageUrl={edgeDetectionResult} 
            />
          )}
        </div>
      </main>
    </div>
  );
};

export default App;
