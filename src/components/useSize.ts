import {useEffect, useRef, useState} from "react";
import type {RefObject} from "react";

export interface Size {
  width: number;
  height: number;
}

/** A ref for an element, and the size of that element: 0 by 0 until it is laid out. */
export function useSize<E extends HTMLElement>(): [RefObject<E | null>, Size] {
  const ref = useRef<E>(null);
  const [size, setSize] = useState<Size>({width: 0, height: 0});

  useEffect(() => {
    const element = ref.current!;
    const observer = new ResizeObserver(() => setSize({width: element.clientWidth, height: element.clientHeight}));
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  return [ref, size];
}
