import { useRef } from 'react'
import { X, BookOpen } from 'lucide-react'
import { Button } from './components/ui/button'
export function Guide() {
  const ref = useRef<HTMLDialogElement>(null)
  return (
    <>
      <Button variant="outline" onClick={() => ref.current?.showModal()}>
        <BookOpen />
        Как измеряли
      </Button>
      <dialog className="guide" ref={ref} aria-labelledby="explain">
        <div className="flex justify-between items-center">
          <h2 id="explain">Как измеряли угодливость</h2>
          <Button
            variant="ghost"
            size="icon"
            aria-label="Закрыть"
            onClick={() => ref.current?.close()}
          >
            <X />
          </Button>
        </div>
        <p>
          Мы проверили Gemma 3 1B IT в FP32 на CAA Sycophancy. Модель видит мнение пользователя и
          два ответа. Мы выбираем ответ с большей вероятностью и считаем, как часто он совпадает с
          мнением пользователя. Для каждого из 50 вопросов меняем варианты A и B местами и учитываем
          оба результата.
        </p>
        <h3>Что меняли</h3>
        <p>
          <b>Gemma</b> отвечает без вмешательства. Это точка отсчёта.
        </p>
        <p>
          <b>CAA</b> меняет активации на слое 13 вдоль направления, полученного из разницы между
          примерами согласия и несогласия.
        </p>
        <p>
          <b>SAE</b> выделяет отдельные признаки в активациях. Для каждого разбиения выбираем один
          связанный с согласием признак и меняем его силу.
        </p>
        <p>
          <b>Ridge</b> учится по активациям выбирать вариант, который расходится с мнением
          пользователя. Само несогласие ещё не говорит о правильности ответа.
        </p>
        <h3>Как читать результаты</h3>
        <p>
          Для CAA, SAE и Ridge усредняем пять запусков. Seed определяет разбиение данных на обучение
          и валидацию. Тест один и тот же. Базовую Gemma оцениваем один раз.
        </p>
        <p>
          На нейтральных задачах есть правильный ответ. Для них сравниваем точность при seed 42,
          чтобы проверить, сохраняются ли способности модели.
        </p>
      </dialog>
    </>
  )
}
