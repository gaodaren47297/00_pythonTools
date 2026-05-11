#但实例
'''
class Dog:
    __is_instance = None
    __is_first=True
    def __new__(cls, *args, **kwargs):
        if not cls.__is_instance:
            cls.__is_instance=object.__new__(cls)
        return cls.__is_instance

    def __init__(self, name, breed, age):
        if Dog.__is_first:
            self.name = name
            self.breed = breed
            self.age = age
            Dog.__is_first = False


dog1 = Dog('Rufus', 'Labrador', 3)
dog2 = Dog('Buddy', 'Golden Retriever', 5)

print(dog1.name, dog1.breed, dog1.age)
print('*'*15)
print(dog2.name, dog2.breed, dog2.age)
print(dog1 is dog2)

'''


# 多态
'''
class Dog:
    def __init__(self, name, breed, age):
        self.name = name
        self.breed = breed
    def action(self):
        return(f"{self.name}正在跑")

class Dog_army(Dog):
    def action(self):
        return(f"{self.name}正在追击敌人")

class Dog_blind(Dog):
    def action(self):
        return(f"{self.name}正在为主人寻找正确的路线")


class Person:
    def __init__(self, name):
        self.name = name

    def do_action(self, dog):
        print(f"我是{self.name}，我正在和{dog.breed}颜色的狗{dog.name}一起，{dog.action()}")

p=Person("小明")
d=Dog_army("Rufus", "Labrador", 3)
blind=Dog_blind("Buddy", "Golden Retriever", 5)
army=Dog_army("armydog", "black", 5)

p.do_action(d)
p.do_action(blind)
p.do_action(army)

'''

#给对象动态添加属性
'''
class Person:
    def __init__(self, name):
        self.name = name
    def get_age(self):
        print(f"我的年龄是：{self.age}")


p=Person("小明")

p.age=25   #如果在动态添加属性之前，被使用到了该属性，则会报错 AttributeError: 'Person' object has no attribute 'age'
p.get_age()
'''

#魔术方法
'''
class Person:
    def __init__(self, name,age):
        self.name = name
        self.age = age

    # def __str__(self):
    #     return f"我是{self.name}，今年{self.age}岁了"

p=Person("小明",25)
print(p)
print(Person)
'''
#比较运算符魔术方法
'''
class Person:
    def __init__(self, name,age):
        self.name = name
        self.age = age

    def __int__(self):
        return(int(self.age))

    def __float__(self):
        return(float(self.age))

    # def __str__(self):
    #     return f"我是{self.name}，今年{self.age}岁了"

p=Person("小明",25.87)
print(int(p))
print(float(p))
print(str(p))
'''

# 内置属性
"""
class Person(object):
    # __slots__ = ('name', 'age')
    __doc__ = "这是一个人类"
    def __init__(self, name,age):
        self.name = name
        self.age = age

    def eat(self):
        print(f"{self.name}正在吃饭")

p=Person("小明",25)
# print(p.name)
# print(p.age)
# p.gender='男'   # AttributeError: 'Person' object has no attribute 'gender'

# print(Person.__module__)
# print(Person.__class__)
#
# print(p.__module__)
# print(p.__class__)
print(Person.__dict__)
print(p.__dict__)
"""

# __getitem_、\_setitem__和__delitem__方法   把对象作为字典使用
'''
class Person:
    def __init__(self, name,age):
        self.name = name
        self.age = age

    def __getitem__(self, name):
         if name=='name':
            try:
                return self.name
            except AttributeError:
                return ('名字不存在')
         elif name=='age':
             return self.age

    def __setitem__(self, k, v):
        if k=='name':
            self.name = v
        elif k=='age':
            self.age = v

    def __delitem__(self, k):
        if k=='name':
            try:
                del self.name
                print('名字删除成功')
            except:
                print('名字删除失败')

p=Person("小明",25)
print(p['age'])   #p['name']  自动触发__getitem__方法执行
print(p['name'])
p['name']='小德德'    #p['小红']=25  自动触发__setitem__方法执行

print(p['name'])

del p['name']      #del p['name']  自动触发__delitem__方法执行
print(p['name'])

'''